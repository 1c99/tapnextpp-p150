"""M2: the full 12-block online step on the p150a, states kept on the device, against the upstream fp32 CPU chain on
the first frames of a real clip, then the per-frame time of the traced step.

    python code/scripts/m2_step.py --out <json>

Frames 0..3 run eagerly (frame 0 without state; 1 compiles the steady-state programs), then the steady-state step
is captured as a trace and every later frame replays it. Accuracy rows cover frames 0 .. --check-frames - 1, eager and
traced. Speed: the median over --bench-frames traced frames after --warmup more, of (a) the device step alone (token
upload, execute_trace, read of the point rows) and (b) the whole track_frame (also the host preprocessing, patch
embedding, query embedding and heads).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_tapnextpp import host, upstream  # noqa: E402
from tt_tapnextpp._vendor.tt_med_common.metrics import stage_metrics  # noqa: E402
from tt_tapnextpp.arch import IMAGE, IMAGE_TOKENS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_block import CLIP, frames, grid_queries  # noqa: E402

EAGER_FRAMES = 4


def r(x: float, n: int = 3) -> float:
    return round(float(x), n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--check-frames", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--bench-frames", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--clip", type=Path, default=CLIP)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    _, _, _, utils = upstream.modules()
    net = upstream.load_tapnext()
    F = frames(a.clip, 145)
    H, W = F[0].shape[:2]
    qxy = grid_queries(W, H).astype(np.float32)
    q = utils.make_query_tensor(utils.display_to_model(qxy, H, W), "cpu")
    Q = len(qxy)

    # fp32 CPU reference of the first frames: the upstream forward, written out so the point rows are visible
    ref, cache, cpu_ms = [], [None] * len(net.blocks), []
    with torch.no_grad():
        for f in range(a.check_frames):
            t0 = time.perf_counter()
            x = host.tokens(net, utils.preprocess_frame(F[f], torch.device("cpu")), q, f)[None, None]
            for i, blk in enumerate(net.blocks):
                x, cache[i] = blk(x, cache=cache[i])
            pts = net.encoder_norm(x)[0, 0, IMAGE_TOKENS:]
            tr, vis = host.heads(net, pts)
            cpu_ms.append((time.perf_counter() - t0) * 1e3)
            ref.append((pts.clone(), tr.clone(), vis.clone()))
    del cache
    print(json.dumps({"cpu_fp32_ms_per_frame": [r(m, 1) for m in cpu_ms], "threads": a.threads}), flush=True)

    import ttnn

    from tt_tapnextpp._vendor.tt_med_common.device import open_p150
    from tt_tapnextpp.tt.model import TRACE_REGION_SIZE, TtTAPNext
    from tt_tapnextpp.tt.profiles import PROFILES

    rows, timing = [], {"eager_ms": [], "device_ms": [], "track_frame_ms": [], "host_pre_ms": [], "host_heads_ms": []}
    with open_p150(trace_region_size=TRACE_REGION_SIZE) as dev:
        enc = TtTAPNext(dev, net, Q, PROFILES[a.profile])
        net.blocks = torch.nn.ModuleList()  # the host block weights are not used after the upload
        enc.reset()
        total = a.check_frames + a.warmup + a.bench_frames
        for f in range(total):
            if f == EAGER_FRAMES:
                t0 = time.perf_counter()
                enc.capture()
                timing["capture_ms"] = r((time.perf_counter() - t0) * 1e3, 1)
            fr = F[f % len(F)]
            t0 = time.perf_counter()
            video = utils.preprocess_frame(fr, torch.device("cpu"), IMAGE)
            x = host.tokens(net, video, q, enc.frame)
            t1 = time.perf_counter()
            pts = enc.step(x)
            t2 = time.perf_counter()
            tr, vis = host.heads(net, pts)
            xy = utils.model_to_display(tr.numpy()[:, ::-1].copy(), H, W, IMAGE)
            t3 = time.perf_counter()
            if f < EAGER_FRAMES:
                timing["eager_ms"].append(r((t2 - t1) * 1e3, 2))
            elif f >= a.check_frames + a.warmup:
                timing["device_ms"].append((t2 - t1) * 1e3)
                timing["track_frame_ms"].append((t3 - t0) * 1e3)
                timing["host_pre_ms"].append((t1 - t0) * 1e3)
                timing["host_heads_ms"].append((t3 - t2) * 1e3)
            if f < a.check_frames:
                rp, rt, rv = ref[f]
                d = (tr - rt).norm(dim=-1)
                rows.append({"frame": f, "mode": "eager" if f < EAGER_FRAMES else "trace",
                             "point_rows": {k: r(v, 7) for k, v in stage_metrics(rp, pts).items()},
                             "track_dist_px_median": r(d.median(), 4), "track_dist_px_max": r(d.max(), 4),
                             "vis_agree": r((vis > 0).eq(rv > 0).float().mean(), 4)})
                print(json.dumps(rows[-1]), flush=True)
            del xy
        enc.close()
        ttnn.synchronize_device(dev)

    def summary(v):
        return {"median": r(statistics.median(v), 2), "p90": r(np.percentile(v, 90), 2), "min": r(min(v), 2),
                "max": r(max(v), 2), "n": len(v)}

    out = {"clip": a.clip.name, "points": Q, "tokens": enc.n, "profile": a.profile, "check": rows,
           "cpu_fp32_ms_per_frame_today": {"threads": a.threads, "frames_1_on": summary(cpu_ms[1:])},
           "eager_ms_frames_0_3": timing["eager_ms"], "capture_ms": timing.get("capture_ms"),
           "traced": {k: summary(timing[k]) for k in ("device_ms", "track_frame_ms", "host_pre_ms", "host_heads_ms")},
           "where": {"host": ["preprocess_frame", "patch conv + position embedding", "query embedding", "heads"],
                     "device": ["12 TRecViT blocks", "final LayerNorm", "point-row slice", "all recurrent states"]}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("eager_ms_frames_0_3", "capture_ms", "traced")}), flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
