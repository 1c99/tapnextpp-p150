"""M3 step 2: track the synthetic-motion sequences with one of the three runs of GATES.md.

    python code/scripts/m3_track.py --mode fp32|bf16|device --seq frame0|frame200 --work <dir> --out <json>
        [--max-seconds S]

fp32    the upstream TAPNextPP wrapper (track_frame) in fp32 on the CPU
bf16    the same host parts in fp32 (preprocessing, patch and query embedding, heads, all upstream code) and the
        encoder (12 TRecViT blocks + final LayerNorm, upstream modules) in bf16: weights and activations bf16, the
        RG-LRU state fp32 as upstream's rnn_scan keeps it. The same split as the device run.
device  the port: tt_tapnextpp.tt.model.DeviceTracker, frames 0-1 eager, the steady state traced

CPU runs stop after --max-seconds, save their state under <work> and exit 3; run them again to continue. The device
run does a whole sequence in one go. The output JSON holds the positions (display px), visibility and per-frame time.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_tapnextpp import host, m3, upstream  # noqa: E402
from tt_tapnextpp.arch import IMAGE, IMAGE_TOKENS  # noqa: E402

MORE = 3
CANONICAL = ("ATEN_CPU_CAPABILITY", "MKL_CBWR", "ONEDNN_MAX_CPU_ISA", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


class Bf16Encoder:
    """The upstream blocks and final norm in bf16; host parts stay with the fp32 net."""

    def __init__(self, net):
        self.blocks = copy.deepcopy(net.blocks).to(torch.bfloat16)
        self.norm = copy.deepcopy(net.encoder_norm).to(torch.bfloat16)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, cache: list):
        h = x.to(torch.bfloat16)[None, None]
        for i, blk in enumerate(self.blocks):
            h, cache[i] = blk(h, cache=cache[i])
        return self.norm(h)[0, 0, IMAGE_TOKENS:].float(), cache


def env_info(threads: int) -> dict:
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout
    return {"torch": torch.__version__, "numpy": np.__version__, "threads": threads,
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "env": {k: os.environ.get(k) for k in CANONICAL}, "commit": commit.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fp32", "bf16", "device"), required=True)
    ap.add_argument("--seq", choices=[n for n, _ in m3.STARTS], required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=240)
    ap.add_argument("--profile", default="accurate")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t_start = time.perf_counter()
    z = np.load(a.work / "motion.npz")
    frames, q = z[f"{a.seq}_frames"], z[f"{a.seq}_queries"]
    T, H, W = frames.shape[:3]
    _, _, _, utils = upstream.modules()
    net = upstream.load_tapnext()
    part = a.work / f"{a.mode}_{a.seq}.part.pt"
    done = torch.load(part, weights_only=False) if part.exists() else {"pos": [], "vis": [], "ms": [], "state": None}
    pos, vis, ms = done["pos"], done["vis"], done["ms"]

    if a.mode == "device":
        if pos:
            raise RuntimeError(f"{part} exists: the device run does a whole sequence in one process")
        from tt_tapnextpp._vendor.tt_med_common.device import open_p150
        from tt_tapnextpp.tt.model import TRACE_REGION_SIZE, DeviceTracker, TtTAPNext
        from tt_tapnextpp.tt.profiles import PROFILES

        with open_p150(trace_region_size=TRACE_REGION_SIZE) as dev:
            enc = TtTAPNext(dev, net, len(q), PROFILES[a.profile])
            net.blocks = torch.nn.ModuleList()
            tr = DeviceTracker(net, enc, utils)
            for t in range(T):
                if t == 2:
                    enc.capture()
                s = time.perf_counter()
                p, v = tr.track_frame(frames[t], q if t == 0 else None)
                ms.append((time.perf_counter() - s) * 1e3)
                pos.append(p)
                vis.append(v)
            enc.close()
    elif a.mode == "fp32":
        m, st = upstream.wrapper(net), done["state"]
        for t in range(len(pos), T):
            s = time.perf_counter()
            p, v, st = m.track_frame(frames[t], q if t == 0 else None, st)
            ms.append((time.perf_counter() - s) * 1e3)
            pos.append(p)
            vis.append(v)
            if t < T - 1 and time.perf_counter() - t_start > a.max_seconds:
                break
        done["state"] = st
    else:
        enc = Bf16Encoder(net)
        net.blocks = torch.nn.ModuleList()
        st = done["state"] or [None] * len(enc.blocks)
        query = utils.make_query_tensor(utils.display_to_model(q, H, W, IMAGE), "cpu")
        for t in range(len(pos), T):
            s = time.perf_counter()
            x = host.tokens(net, utils.preprocess_frame(frames[t], torch.device("cpu"), IMAGE), query, t)
            rows, st = enc(x, st)
            tracks, logit = host.heads(net, rows)
            p = utils.model_to_display(tracks.numpy()[:, ::-1].copy(), H, W, IMAGE)
            ms.append((time.perf_counter() - s) * 1e3)
            pos.append(p)
            vis.append((logit > 0).numpy())
            if t < T - 1 and time.perf_counter() - t_start > a.max_seconds:
                break
        done["state"] = st

    if len(pos) < T:
        torch.save(done, part)
        print(f"{a.mode} {a.seq}: {len(pos)}/{T} frames, state saved", flush=True)
        sys.exit(MORE)
    out = {"mode": a.mode, "seq": a.seq, "frames": T, "points": len(q), "size": [W, H],
           "profile": a.profile if a.mode == "device" else None, "host": env_info(a.threads),
           "ms_per_frame": [round(v, 2) for v in ms], "ms_median_frames_1_on": round(float(np.median(ms[1:])), 2),
           "positions": np.stack(pos).astype(np.float32).tolist(), "visible": np.stack(vis).astype(bool).tolist()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out) + "\n")
    part.unlink(missing_ok=True)
    print(f"{a.mode} {a.seq}: done, median {out['ms_median_frames_1_on']} ms/frame, wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
