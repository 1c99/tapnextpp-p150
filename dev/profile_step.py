"""Where the time of one steady-state step goes: host parts on the CPU, and the device step split into Griffin and
ViT per block (eager, with a device synchronize between parts, so each figure includes one dispatch round trip).

    python dev/profile_step.py --out <json>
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/scripts"))
from m1_block import CLIP, frames, grid_queries  # noqa: E402
from tt_tapnextpp import host, upstream  # noqa: E402
from tt_tapnextpp.arch import IMAGE  # noqa: E402


def med(v):
    return round(statistics.median(v), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(4)
    _, _, _, utils = upstream.modules()
    net = upstream.load_tapnext()
    F = frames(CLIP, a.frames + 1)
    H, W = F[0].shape[:2]
    q = utils.make_query_tensor(utils.display_to_model(grid_queries(W, H).astype(np.float32), H, W), "cpu")
    hostt = {"preprocess": [], "video_tokens": [], "point_tokens": [], "heads": []}
    with torch.no_grad():
        for f in range(1, a.frames + 1):
            t0 = time.perf_counter()
            v = utils.preprocess_frame(F[f], torch.device("cpu"), IMAGE)
            t1 = time.perf_counter()
            vt = host.video_tokens(net, v)
            t2 = time.perf_counter()
            pt = host.point_tokens(net, q, f)
            t3 = time.perf_counter()
            host.heads(net, pt)
            t4 = time.perf_counter()
            for k, d in zip(hostt, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                hostt[k].append(d * 1e3)
    del vt
    out = {"host_ms": {k: med(v) for k, v in hostt.items()}}
    print(json.dumps(out), flush=True)

    import ttnn

    from tt_tapnextpp._vendor.tt_med_common.device import open_p150
    from tt_tapnextpp.tt.model import TtTAPNext
    from tt_tapnextpp.tt.profiles import PROFILES

    with open_p150() as dev:
        enc = TtTAPNext(dev, net, q.shape[1], PROFILES["accurate"])
        enc.reset()
        x0 = host.tokens(net, utils.preprocess_frame(F[0], torch.device("cpu"), IMAGE), q, 0)
        enc.step(x0)  # frame 0
        parts = {"griffin": [[] for _ in enc.blocks], "vit": [[] for _ in enc.blocks], "upload": [], "final": []}
        for f in range(1, a.frames + 1):
            x = host.tokens(net, utils.preprocess_frame(F[f], torch.device("cpu"), IMAGE), q, f)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            h = ttnn.from_torch(x[None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            ttnn.synchronize_device(dev)
            parts["upload"].append((time.perf_counter() - t0) * 1e3)
            xin = h
            for i, ((g, v), st) in enumerate(zip(enc.blocks, enc.states)):
                t0 = time.perf_counter()
                y = enc.op.griffin(g, h, st, first=False)
                ttnn.synchronize_device(dev)
                t1 = time.perf_counter()
                z = enc.op.vit(v, y)
                ttnn.synchronize_device(dev)
                t2 = time.perf_counter()
                ttnn.deallocate(y)
                if h is not xin:
                    ttnn.deallocate(h)
                h = z
                parts["griffin"][i].append((t1 - t0) * 1e3)
                parts["vit"][i].append((t2 - t1) * 1e3)
            t0 = time.perf_counter()
            zf = ttnn.layer_norm(h, weight=enc.norm_w, bias=enc.norm_b, epsilon=1e-5, compute_kernel_config=enc.ln)
            p = ttnn.slice(zf, [0, 1024, 0], [1, enc.n, 768])
            ttnn.to_torch(p)
            parts["final"].append((time.perf_counter() - t0) * 1e3)
            for t in (zf, p, h, xin):
                ttnn.deallocate(t)
            enc.frame += 1
    out["device_ms"] = {"upload": med(parts["upload"]), "final_norm_slice_read": med(parts["final"]),
                        "griffin_per_block": [med(v) for v in parts["griffin"]],
                        "vit_per_block": [med(v) for v in parts["vit"]]}
    out["device_ms"]["griffin_sum"] = round(sum(out["device_ms"]["griffin_per_block"]), 2)
    out["device_ms"]["vit_sum"] = round(sum(out["device_ms"]["vit_per_block"]), 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
