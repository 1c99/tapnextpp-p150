"""Per-op time of one steady-state block step (eager, device synchronize after every op, so each figure includes one
dispatch round trip of roughly 10-20 us). Ops are keyed by call order inside the step.

    python dev/profile_ops.py --block 5 --out <json>
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from tt_tapnextpp import upstream  # noqa: E402
from tt_tapnextpp.arch import WIDTH  # noqa: E402

OPS = ("rms_norm", "typecast", "linear", "gelu", "multiply", "add", "addcmul", "sigmoid_accurate", "exp", "rsub",
       "sqrt", "copy", "layer_norm", "deallocate")
TRANSFORMER = ("split_query_key_value_and_split_heads", "scaled_dot_product_attention")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    net = upstream.load_tapnext()
    blk = net.blocks[a.block]
    del net

    import ttnn

    from tt_tapnextpp._vendor.tt_med_common.device import open_p150
    from tt_tapnextpp.tt.block import BlockState, TRecViTStep, upload_griffin, upload_vit
    from tt_tapnextpp.tt.profiles import PROFILES
    from tt_tapnextpp.weights import block_tensors

    n = 1168
    prof = PROFILES["accurate"]
    times: dict[str, list] = collections.defaultdict(list)
    counter = collections.Counter()
    with open_p150() as dev:
        def timed(name, fn):
            @functools.wraps(fn)
            def w(*args, **kw):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                out = fn(*args, **kw)
                ttnn.synchronize_device(dev)
                if name != "deallocate":
                    counter[name] += 1
                    times[f"{counter['_all']:02d}.{name}"].append((time.perf_counter() - t0) * 1e3)
                    counter["_all"] += 1
                return out
            return w

        step = TRecViTStep(dev, n, prof)
        g, v = block_tensors(blk.state_dict())
        gd, vd = upload_griffin(dev, g, prof), upload_vit(dev, v, prof)
        st = BlockState(dev, n)
        gen = torch.Generator().manual_seed(0)
        originals = {k: getattr(ttnn, k) for k in OPS}
        originals_tr = {k: getattr(ttnn.transformer, k) for k in TRANSFORMER}
        for f in range(a.frames):
            x = ttnn.from_torch(torch.randn(1, n, WIDTH, generator=gen) * 5, dtype=ttnn.float32,
                                layout=ttnn.TILE_LAYOUT, device=dev)
            if f >= 2:
                for k, fn in originals.items():
                    setattr(ttnn, k, timed(k, fn))
                for k, fn in originals_tr.items():
                    setattr(ttnn.transformer, k, timed(k, fn))
                counter.clear()
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            y = step(gd, vd, x, st, first=f == 0)
            ttnn.synchronize_device(dev)
            total = (time.perf_counter() - t0) * 1e3
            for k, fn in originals.items():
                setattr(ttnn, k, fn)
            for k, fn in originals_tr.items():
                setattr(ttnn.transformer, k, fn)
            if f >= 2:
                times["_step_total_with_syncs"].append(total)
            ttnn.deallocate(y)
            ttnn.deallocate(x)
    med = {k: round(statistics.median(v), 4) for k, v in sorted(times.items())}
    by_kind = collections.defaultdict(float)
    for k, v in med.items():
        if "." in k:
            by_kind[k.split(".", 1)[1]] += v
    out = {"block": a.block, "tokens": n, "per_op_ms": med,
           "by_kind_ms": {k: round(v, 3) for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["by_kind_ms"]), flush=True)
    print(json.dumps(med), flush=True)


if __name__ == "__main__":
    main()
