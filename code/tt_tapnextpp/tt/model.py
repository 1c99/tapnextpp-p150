"""The 12-block online step on the p150a, with every recurrent state kept on the device between frames, and the
frame-by-frame tracker around it.

Where each part runs (M2):
  host    frame resize and normalise (upstream utils.preprocess_frame), the 8 x 8 patch conv and position embedding,
          the query embedding (grid_sample of the sin-cos table on frame 0, the mask token after), the coordinate
          head with its windowed soft-argmax and the visibility head, all upstream code in fp32
  device  the 12 TRecViT blocks (Griffin + ViT), the final LayerNorm, the slice of the Q point rows; the RG-LRU state
          and the conv1d history of all 12 blocks (fp32) stay in device DRAM from frame to frame

Frame 0 runs eagerly (no state yet, the RG-LRU skips its normaliser). Frame 1 runs eagerly too, which compiles the
steady-state programs; after it `capture()` records the steady-state step as one metal trace, and frames 2 onward
replay it: one host-to-device copy of the tokens, execute_trace, one read of the Q point rows.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

import ttnn

from .. import host
from .._vendor.tt_med_common.vit import Profile
from ..arch import DEPTH, FINAL_LN_EPS, IMAGE, IMAGE_TOKENS, WIDTH, tokens
from ..weights import block_tensors
from .block import BlockState, TRecViTStep, upload_griffin, upload_vit

TRACE_REGION_SIZE = 200 << 20
CQ = 0
# Step options of the shipped path. Both are bit-identical to the first version (A/B over 68 frames, outputs and all
# states, packaging/evidence/p150/wavefive-r7-9700x/opt/): h updated in place, and SDPA q chunks of 160 tokens, which
# give 12 heads x 8 chunks = 96 work units, one wave on the 110-core grid, instead of 120 units in two waves.
STEP_DEFAULTS = {"inplace_h": True, "sdpa_q_chunk": 160}


class TtTAPNext:
    """Device weights and states for `points` query points (the token count is fixed per instance)."""

    def __init__(self, device, net, points: int, profile: Profile, step_options: dict | None = None):
        """step_options: TRecViTStep options, STEP_DEFAULTS when None ({} is the first version's ops)."""
        self.device, self.points, self.profile = device, points, profile
        self.n = tokens(points)
        self.op = TRecViTStep(device, self.n, profile, **(STEP_DEFAULTS if step_options is None else step_options))
        self.blocks = []
        for blk in net.blocks:
            g, v = block_tensors(blk.state_dict())
            self.blocks.append((upload_griffin(device, g, profile), upload_vit(device, v, profile)))
        up = lambda t: ttnn.from_torch(t.detach().float().reshape(1, -1), dtype=ttnn.bfloat16,
                                       layout=ttnn.TILE_LAYOUT, device=device)
        self.norm_w, self.norm_b = up(net.encoder_norm.weight), up(net.encoder_norm.bias)
        self.ln = self.op.ln
        self.states = [BlockState(device, self.n) for _ in range(DEPTH)]
        self.zeros = ttnn.from_torch(torch.zeros(1, self.n, WIDTH), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                     device=device)
        self.frame = 0
        self.input = self.output = self.trace_id = None

    def variant(self, **step_options) -> "TtTAPNext":
        """Another encoder on the same uploaded weights, with other step options and its own states (A/B runs)."""
        other = copy.copy(self)
        other.op = TRecViTStep(self.device, self.n, self.profile, **step_options)
        other.states = [BlockState(self.device, self.n) for _ in range(DEPTH)]
        other.frame, other.input, other.output, other.trace_id = 0, None, None, None
        return other

    # -- device graph
    def encode(self, x, first: bool):
        """Device tokens (1, N, D) fp32 (kept) -> the Q point rows after the final LayerNorm, (1, Q, D) fp32."""
        h = x
        for (g, v), st in zip(self.blocks, self.states):
            y = self.op(g, v, h, st, first)
            if h is not x:
                ttnn.deallocate(h)
            h = y
        z = ttnn.layer_norm(h, weight=self.norm_w, bias=self.norm_b, epsilon=FINAL_LN_EPS,
                            compute_kernel_config=self.ln)
        ttnn.deallocate(h)
        p = ttnn.slice(z, [0, IMAGE_TOKENS, 0], [1, self.n, WIDTH])
        ttnn.deallocate(z)
        return p

    def reset(self) -> None:
        """Start a new video: zero every state (in place, so a captured trace stays valid)."""
        for st in self.states:
            st.zero_(self.zeros)
        self.frame = 0

    def capture(self) -> None:
        """Record the steady-state step (frame >= 1) as a trace. Run at least one eager frame >= 1 first, so every
        program is compiled; needs the device opened with trace_region_size > 0."""
        if self.trace_id is not None:
            raise RuntimeError("already captured")
        self.input = ttnn.from_torch(torch.zeros(1, self.n, WIDTH), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                     device=self.device)
        self.trace_id = ttnn.begin_trace_capture(self.device, cq_id=CQ)
        self.output = self.encode(self.input, first=False)
        ttnn.end_trace_capture(self.device, self.trace_id, cq_id=CQ)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """Host tokens (N, D) fp32 of the next frame -> host point rows (Q, D) fp32; advances every state."""
        first = self.frame == 0
        if self.trace_id is not None and not first:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(x[None].float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.input, cq_id=CQ)
            ttnn.execute_trace(self.device, self.trace_id, cq_id=CQ, blocking=False)
            out = ttnn.to_torch(self.output).float()
        else:
            xd = ttnn.from_torch(x[None].float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            p = self.encode(xd, first)
            out = ttnn.to_torch(p).float()
            ttnn.deallocate(p)
            ttnn.deallocate(xd)
        self.frame += 1
        return out.reshape(self.points, WIDTH)

    def close(self) -> None:
        if self.trace_id is not None:
            ttnn.release_trace(self.device, self.trace_id)
            self.trace_id = None
        for t in (self.input, self.output):
            if t is not None:
                ttnn.deallocate(t)
        self.input = self.output = None


class DeviceTracker:
    """TAPNextPP.track_frame with the encoder on the device: same inputs and outputs as the upstream wrapper."""

    def __init__(self, net, enc: TtTAPNext, utils):
        self.net, self.enc, self.utils = net, enc, utils
        self.query = None

    @torch.no_grad()
    def track_frame(self, frame_bgr: np.ndarray, query_points_xy: np.ndarray | None = None):
        u, h, w = self.utils, *frame_bgr.shape[:2]
        if query_points_xy is not None:
            if len(query_points_xy) != self.enc.points:
                raise ValueError(f"{len(query_points_xy)} points: this encoder was built for {self.enc.points}")
            self.enc.reset()
            self.query = u.make_query_tensor(u.display_to_model(query_points_xy, h, w, IMAGE), "cpu")
        elif self.query is None:
            raise ValueError("the first frame needs query points")
        video = u.preprocess_frame(frame_bgr, torch.device("cpu"), IMAGE)
        x = host.tokens(self.net, video, self.query, self.enc.frame)
        pts = self.enc.step(x)
        tracks, vis = host.heads(self.net, pts)
        xy = tracks.float().numpy()[:, ::-1].copy()
        return u.model_to_display(xy, h, w, IMAGE), (vis > 0).numpy()
