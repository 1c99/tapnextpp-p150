"""M3 step 3: score the three runs (GATES.md) and print the verdict. Reads the six track files and the truth.

    python code/scripts/m3_gate.py --tracks <dir> --work <dir> --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_tapnextpp import m3  # noqa: E402

MODES = ("fp32", "bf16", "device")


def load(d: Path, mode: str, seq: str):
    r = json.loads((d / f"{mode}_{seq}.json").read_text())
    return np.asarray(r["positions"], np.float32), np.asarray(r["visible"], bool), r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    z = np.load(a.work / "motion.npz")
    truth_rows, dist, agree, speed = {}, {m: [] for m in MODES[1:]}, {m: [] for m in MODES[1:]}, {}
    per_seq = {}
    for seq, _ in m3.STARTS:
        truth, tvis = z[f"{seq}_truth"], z[f"{seq}_vis"]
        H, W = z[f"{seq}_frames"].shape[1:3]
        runs = {m: load(a.tracks, m, seq) for m in MODES}
        for m, (p, v, r) in runs.items():
            truth_rows[f"{m}/{seq}"] = m3.truth_metrics(p, v, truth, tvis, W, H)
            if "ms_median_frames_1_on" in r:  # the published track files carry no timing
                speed[f"{m}/{seq}"] = r["ms_median_frames_1_on"]
        rp, rv, _ = runs["fp32"]
        per_seq[seq] = {}
        for m in MODES[1:]:
            d, ag = m3.distance_to_ref(*runs[m][:2], rp, rv, W, H)
            dist[m].append(d)
            agree[m].append(ag)
            per_seq[seq][m] = {"median_px": float(np.median(d)), "p95_px": float(np.percentile(d, 95)),
                               "max_px": float(d.max()), "vis_agree": float(ag.mean())}
    pooled = {}
    for m in MODES[1:]:
        d, ag = np.concatenate(dist[m]), np.concatenate(agree[m])
        pooled[m] = {"median_px": float(np.median(d)), "p95_px": float(np.percentile(d, 95)),
                     "max_px": float(d.max()), "vis_agree": float(ag.mean()), "n": int(d.size)}
    g = m3.gate(pooled["device"], pooled["bf16"])
    out = {"gate": g, "constants": {"K": m3.K, "floor_px": m3.FLOOR_PX, "floor_agree": m3.FLOOR_AGREE},
           "to_fp32_pooled": pooled, "to_fp32_per_sequence": per_seq, "vs_truth": truth_rows,
           "ms_per_frame_median": speed}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(g, indent=1))
    for k, v in truth_rows.items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})
    print(json.dumps(pooled, indent=1))
    print("VERDICT", g["verdict"])


if __name__ == "__main__":
    main()
