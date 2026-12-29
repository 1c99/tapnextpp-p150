"""Exact comparison of two m3_track.py outputs: positions and visibility, bit for bit.

    python dev/bitcheck_tracks.py <reference.json> <candidate.json>      (exit 1 unless identical)
"""

import json
import sys

import numpy as np

a, b = (json.loads(open(p).read()) for p in sys.argv[1:3])
pa, pb = np.asarray(a["positions"], np.float32), np.asarray(b["positions"], np.float32)
va, vb = np.asarray(a["visible"], bool), np.asarray(b["visible"], bool)
same = pa.shape == pb.shape and bool(np.array_equal(pa.view(np.uint32), pb.view(np.uint32))) and bool((va == vb).all())
diff = float(np.abs(pa - pb).max()) if pa.shape == pb.shape else float("nan")
print(json.dumps({"reference": sys.argv[1].rsplit("/", 1)[-1], "candidate": sys.argv[2].rsplit("/", 1)[-1],
                  "bit_identical": same, "max_abs_px": diff, "frames": int(pa.shape[0]),
                  "ms_median_ref": a.get("ms_median_frames_1_on"), "ms_median_new": b.get("ms_median_frames_1_on")}))
sys.exit(0 if same else 1)
