"""M1: one TRecViT block on the p150a, frame 0 (no state) and frame 1 (state carried on the device), against the
upstream block in fp32 on the CPU. Each device block gets the exact fp32 reference input of that block, so the
numbers measure one block, not the chain. Also checks the host mirror (mirror.py) against upstream.

    python code/scripts/m1_block.py --blocks 0 6 11 --out <json>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_tapnextpp import host, mirror, upstream  # noqa: E402
from tt_tapnextpp._vendor.tt_med_common.metrics import stage_metrics  # noqa: E402
from tt_tapnextpp.arch import IMAGE_TOKENS, WIDTH  # noqa: E402
from tt_tapnextpp.weights import block_tensors  # noqa: E402

# The test clip is not part of this repository (dev/fetch_inputs.sh).
CLIP = Path(os.environ.get("TAPNEXTPP_CLIP") or Path.home() / "data/tapnextpp-p150/clip/knot_tying.mp4")


def frames(path: Path, n: int) -> list[np.ndarray]:
    import cv2

    cap, out = cv2.VideoCapture(str(path)), []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    if len(out) < n:
        raise RuntimeError(f"{path}: {len(out)} frames, need {n}")
    return out


def grid_queries(w: int, h: int, n: int = 12) -> np.ndarray:
    """The first-test query grid: n x n points over 20-80 % of the frame, display pixels [x, y]."""
    return np.stack(np.meshgrid(np.linspace(.2, .8, n) * w, np.linspace(.2, .8, n) * h), -1).reshape(-1, 2)


def metrics(golden: torch.Tensor, actual: torch.Tensor) -> dict:
    return {k: round(v, 7) if isinstance(v, float) else v for k, v in stage_metrics(golden, actual).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, nargs="+", default=[0])
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--clip", type=Path, default=CLIP)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    _, _, _, utils = upstream.modules()
    net = upstream.load_tapnext()
    F = frames(a.clip, a.frames)
    H, W = F[0].shape[:2]
    q = utils.make_query_tensor(utils.display_to_model(grid_queries(W, H).astype(np.float32), H, W), "cpu")
    last = max(a.blocks)
    xin, xout, caches = {}, {}, [None] * (last + 1)
    with torch.no_grad():
        for f, fr in enumerate(F):
            x = host.tokens(net, utils.preprocess_frame(fr, torch.device("cpu")), q, f)[None, None]
            for i in range(last + 1):
                if i in a.blocks:
                    xin[i, f] = x[0, 0].clone()
                x, caches[i] = net.blocks[i](x, cache=caches[i])
                if i in a.blocks:
                    xout[i, f] = (x[0, 0].clone(), caches[i].rg_lru_state.clone(), caches[i].conv1d_state.clone())
    n_tok = xin[0, 0].shape[0]
    report = {"clip": a.clip.name, "frames": a.frames, "tokens": n_tok, "points": n_tok - IMAGE_TOKENS,
              "profile": a.profile, "blocks": {}}

    # host mirror against upstream (fp32 both)
    for b in a.blocks:
        g, v = block_tensors(net.blocks[b].state_dict())
        st, rows = mirror.State.zeros(n_tok), []
        for f in range(a.frames):
            y, st = mirror.block_step(g, v, xin[b, f], st, first=f == 0)
            ref_y, ref_h, ref_c = xout[b, f]
            rows.append({"frame": f, "out": metrics(ref_y, y), "h": metrics(ref_h, st.h),
                         "conv": metrics(ref_c, st.conv.permute(1, 0, 2))})
        report["blocks"][str(b)] = {"mirror_vs_fp32": rows}
    print(json.dumps({"mirror": {b: r["mirror_vs_fp32"] for b, r in report["blocks"].items()}}), flush=True)

    import ttnn

    from tt_tapnextpp._vendor.tt_med_common.device import open_p150
    from tt_tapnextpp.tt.block import BlockState, TRecViTStep, upload_griffin, upload_vit
    from tt_tapnextpp.tt.profiles import PROFILES

    prof = PROFILES[a.profile]
    with open_p150() as dev:
        step = TRecViTStep(dev, n_tok, prof)
        for b in a.blocks:
            g, v = block_tensors(net.blocks[b].state_dict())
            gd, vd = upload_griffin(dev, g, prof), upload_vit(dev, v, prof)
            st, rows = BlockState(dev, n_tok), []
            for f in range(a.frames):
                x = ttnn.from_torch(xin[b, f][None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
                t0 = time.perf_counter()
                y = step(gd, vd, x, st, first=f == 0)
                yh = ttnn.to_torch(y).float().reshape(-1, WIDTH)
                ms = (time.perf_counter() - t0) * 1e3
                s = st.to_host()
                ref_y, ref_h, ref_c = xout[b, f]
                conv = torch.stack([s["s0"], s["s1"], s["s2"]], dim=1)
                rows.append({"frame": f, "eager_ms_incl_readback": round(ms, 2),
                             "out": metrics(ref_y, yh), "out_points": metrics(ref_y[IMAGE_TOKENS:], yh[IMAGE_TOKENS:]),
                             "h": metrics(ref_h, s["h"]), "conv": metrics(ref_c, conv)})
                ttnn.deallocate(x)
                ttnn.deallocate(y)
            st.deallocate()
            report["blocks"][str(b)]["device_vs_fp32"] = rows
            print(json.dumps({"block": b, "device": rows}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
