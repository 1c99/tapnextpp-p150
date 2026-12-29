"""M3 step 1: draw the two synthetic-motion sequences once, so the fp32, bf16 and device runs read the same frames.

    python code/scripts/m3_motion.py --work <dir> --out <json>

Writes <work>/motion.npz (frames, truth, visibility, queries per sequence; not committed, about 110 MB) and a small
JSON with its sha256 and the sequence shapes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_tapnextpp import m3  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_block import CLIP  # noqa: E402


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clip", type=Path, default=CLIP)
    a = ap.parse_args()
    cap, F = cv2.VideoCapture(str(a.clip)), []
    while len(F) < 400:
        ok, f = cap.read()
        if not ok:
            break
        F.append(f)
    arrays, info = {}, {"clip": a.clip.name, "clip_frames": len(F), "cv2": cv2.__version__, "numpy": np.__version__,
                        "sequences": {}}
    for name, start in m3.STARTS:
        idx = min(start, len(F) - 1)
        frames, truth, vis, q = m3.make_sequence(F[idx])
        arrays.update({f"{name}_frames": frames, f"{name}_truth": truth, f"{name}_vis": vis, f"{name}_queries": q})
        info["sequences"][name] = {"start_frame": idx, "frames": frames.shape[0], "points": q.shape[0],
                                   "size": [frames.shape[2], frames.shape[1]], "visible_fraction": float(vis[1:].mean())}
    a.work.mkdir(parents=True, exist_ok=True)
    path = a.work / "motion.npz"
    np.savez(path, **arrays)
    info["motion_npz_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
