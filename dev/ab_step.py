"""A/B of two device step variants on the same weights, inputs and frames, alternating on the card: bitwise output
and state comparison per frame, and the traced device time of each.

    python dev/ab_step.py --b inplace_h,sdpa_q_chunk=160 --out <json>     (--a "" is the first version's ops)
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


def opts(s: str) -> dict:
    """"inplace_h,sdpa_q_chunk=160" -> {"inplace_h": True, "sdpa_q_chunk": 160}."""
    out = {}
    for item in filter(None, s.split(",")):
        k, _, v = item.partition("=")
        out[k] = int(v) if v else True
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="")
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-frames", type=int, default=8)
    ap.add_argument("--bench-frames", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(4)
    _, _, _, utils = upstream.modules()
    net = upstream.load_tapnext()
    total = a.check_frames + a.bench_frames
    F = frames(CLIP, 145)
    H, W = F[0].shape[:2]
    q = utils.make_query_tensor(utils.display_to_model(grid_queries(W, H).astype(np.float32), H, W), "cpu")
    X = [host.tokens(net, utils.preprocess_frame(F[f % len(F)], torch.device("cpu"), IMAGE), q, f) for f in range(total)]

    import ttnn

    from tt_tapnextpp._vendor.tt_med_common.device import open_p150
    from tt_tapnextpp.tt.model import TRACE_REGION_SIZE, TtTAPNext
    from tt_tapnextpp.tt.profiles import PROFILES

    rows, ms = [], {"a": [], "b": []}
    with open_p150(trace_region_size=TRACE_REGION_SIZE) as dev:
        A = TtTAPNext(dev, net, q.shape[1], PROFILES["accurate"], step_options=opts(a.a))
        B = A.variant(**opts(a.b))
        net.blocks = torch.nn.ModuleList()
        A.reset()
        B.reset()
        for f in range(2):
            ya, yb = A.step(X[f]), B.step(X[f])
            rows.append({"frame": f, "mode": "eager", "equal": bool(torch.equal(ya, yb)),
                         "max_abs": float((ya - yb).abs().max())})
        A.capture()
        B.capture()
        for f in range(2, total):
            order = (("a", A), ("b", B)) if f % 2 == 0 else (("b", B), ("a", A))
            out = {}
            for name, enc in order:
                t0 = time.perf_counter()
                out[name] = enc.step(X[f])
                if f >= a.check_frames:
                    ms[name].append((time.perf_counter() - t0) * 1e3)
            rows.append({"frame": f, "mode": "trace", "equal": bool(torch.equal(out["a"], out["b"])),
                         "max_abs": float((out["a"] - out["b"]).abs().max())})
        states_equal = all(torch.equal(sa.to_host()[k], sb.to_host()[k])
                           for sa, sb in zip(A.states, B.states) for k in sa.NAMES)
        A.close()
        B.close()
        ttnn.synchronize_device(dev)
    res = {"a": a.a or "default", "b": a.b, "frames_equal": sum(r["equal"] for r in rows), "frames": len(rows),
           "max_abs_any_frame": max(r["max_abs"] for r in rows), "states_equal_at_end": states_equal,
           "device_ms_median": {k: round(statistics.median(v), 3) for k, v in ms.items()}, "n_timed": len(ms["a"]),
           "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
