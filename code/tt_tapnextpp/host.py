"""The host parts of one online step, written as the upstream TAPNext.forward computes them (same calls, same order),
so the device sees exactly the upstream block-0 input and the heads see exactly what upstream would do with the
encoder output.

  tokens(net, video, query_points, step)  patch conv + position embedding, query embedding -> (N, D) fp32
  heads(net, point_tokens)                coordinate head (512 logits, windowed soft-argmax) and visibility head
"""

from __future__ import annotations

import torch

from .arch import GRID


@torch.no_grad()
def video_tokens(net, video: torch.Tensor) -> torch.Tensor:
    """video (1, 1, 256, 256, 3) in [-1, 1] -> (1024, D)."""
    x = net.lin_proj(video[:, 0].permute(0, 3, 1, 2))  # (1, D, 32, 32)
    x = x.flatten(2).transpose(1, 2)  # (1, 1024, D), (h w) order as einops 'b c h w -> b (h w) c'
    return (x + net._video_pos_emb(GRID, GRID)[0])[0]


@torch.no_grad()
def point_tokens(net, query_points: torch.Tensor, step: int) -> torch.Tensor:
    """query_points (1, Q, 3) as [t, y, x] in model pixels; online tracking puts them `step` frames back in time, so
    frame 0 gets the query embedding and every later frame the mask token. -> (Q, D)."""
    if step > 0 and bool((query_points[..., 0] == 0).all()):
        # Every query lies in the past, so embed_queries' torch.where picks the mask token for every point (and no
        # point is "unknown"): the same values, without its grid_sample over the 256 x 256 x D table. Bit-exact,
        # tests/test_host_parts.py.
        return net.mask_token[0, 0].expand(query_points.shape[1], -1)
    qp = torch.cat([query_points[..., :1] - step, query_points[..., 1:]], dim=-1)
    return net.embed_queries(1, qp)[0, 0]


@torch.no_grad()
def tokens(net, video: torch.Tensor, query_points: torch.Tensor, step: int) -> torch.Tensor:
    return torch.cat([video_tokens(net, video), point_tokens(net, query_points, step)], dim=0)


@torch.no_grad()
def heads(net, points: torch.Tensor):
    """points (Q, D) after the final LayerNorm -> tracks (Q, 2) [y, x] model pixels, visibility logits (Q,)."""
    tracks, _, vis = net.prediction_heads(points.float()[None, None])
    return tracks[0, 0], vis[0, 0, :, 0]
