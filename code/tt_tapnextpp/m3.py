"""M3 accuracy check: the synthetic-motion protocol of the first CPU test (ports/research/first-tests-2026-12-23/tap.py)
and the gate of GATES.md. Host only (numpy, cv2 for the frames).

Protocol: a real surgical frame is moved by a known smooth motion (camera rotation, zoom and shift plus a soft-tissue
wave), a tool-like bar sweeps over it, the light changes and noise is added, so the true position of every point in
every frame is known. 144 query points on a 12 x 12 grid over 20-80 % of the frame, 60 frames per sequence, two
sequences: start frames 0 and 200 of knot_tying.mp4 (the clip has 145 frames, so the second start is frame 144,
`min(200, frames - 1)`, exactly as in tap.py).
"""

from __future__ import annotations

import numpy as np

FRAMES = 60
STARTS = (("frame0", 0), ("frame200", 200))
GRID_N = 12
THRESHOLDS_PX = (1, 2, 4, 8, 16)

# Gate (GATES.md): fixed before the measured run, never edited after it.
K = 1.5
FLOOR_PX = 0.1
FLOOR_AGREE = 1e-3


def back(t: int, x: np.ndarray, w: int, h: int) -> np.ndarray:
    """Where a pixel of frame t came from in the start frame (tap.py `back`)."""
    c = np.array([w / 2, h / 2])
    a = .25 * np.sin(t / 14)
    s = 1 + .15 * np.sin(t / 19)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    y = (x - c) @ R.T + c + np.array([.10 * w * np.sin(t / 11), .08 * h * np.sin(t / 17)])
    A = .015 * w * np.sin(t / 5)
    return y + np.stack([A * np.sin(y[..., 1] / h * 9), A * np.cos(y[..., 0] / w * 9)], -1)


def queries(w: int, h: int) -> np.ndarray:
    return np.stack(np.meshgrid(np.linspace(.2, .8, GRID_N) * w, np.linspace(.2, .8, GRID_N) * h), -1).reshape(-1, 2)


def make_sequence(f0: np.ndarray, frames: int = FRAMES):
    """(frames (T, H, W, 3) uint8 BGR, truth (T, Q, 2) display px, visible (T, Q) bool, queries (Q, 2)), drawn in the
    order of tap.py with its generator (seed 0 per sequence)."""
    import cv2

    H, W = f0.shape[:2]
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    G = np.stack([gx, gy], -1)
    rng = np.random.default_rng(0)
    q = queries(W, H)
    out, truth, vis = [], [], []
    for t in range(frames):
        b = back(t, G, W, H) if t else G
        f = cv2.remap(f0, b[..., 0].astype(np.float32), b[..., 1].astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
        g = q.copy()
        if t:
            for _ in range(60):
                g = g - (back(t, g, W, H) - q) * .8
            assert np.abs(back(t, g, W, H) - q).max() < .5
        cx = W * (t / frames * 1.6 - .3)
        bar = np.abs(gx - cx - .3 * gy) < .05 * W
        f[bar] = (150, 150, 155)
        f = np.clip(f * (1 + .2 * np.sin(t / 7)) + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8)
        v = (np.abs(g[:, 0] - cx - .3 * g[:, 1]) >= .05 * W) & (g > 2).all(1) & (g[:, 0] < W - 3) & (g[:, 1] < H - 3)
        out.append(f)
        truth.append(g)
        vis.append(v)
    return np.stack(out), np.stack(truth).astype(np.float32), np.stack(vis), q.astype(np.float32)


def model_px(d: np.ndarray, w: int, h: int) -> np.ndarray:
    """Display-pixel differences (..., 2) -> distances in pixels of the 256 x 256 model frame."""
    return np.linalg.norm(d * np.array([256 / w, 256 / h]), axis=-1)


def truth_metrics(pos: np.ndarray, vis_pred: np.ndarray, truth: np.ndarray, vis: np.ndarray, w: int, h: int) -> dict:
    """tap.py's numbers for one sequence, frames 1 .. T-1: median error and delta_avg over visible points, the same
    over the last 10 frames, occlusion accuracy."""
    E, V, P = model_px(pos[1:] - truth[1:], w, h), vis[1:], vis_pred[1:]
    d = lambda e, v: float(np.mean([(e[v] < a).mean() for a in THRESHOLDS_PX])) * 100
    last = slice(-10, None)
    return {"median_px": float(np.median(E[V])), "p95_px": float(np.percentile(E[V], 95)), "delta_avg": d(E, V),
            "last10_median_px": float(np.median(E[last][V[last]])), "last10_delta": d(E[last], V[last]),
            "occlusion_acc": float(np.mean(P == V)) * 100}


def distance_to_ref(pos: np.ndarray, vis_pred: np.ndarray, ref_pos: np.ndarray, ref_vis: np.ndarray,
                    w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Per (frame, point) track distance to the reference in model px and visibility agreement, frames 1 .. T-1,
    every point (visible or not)."""
    return model_px(pos[1:] - ref_pos[1:], w, h).ravel(), (vis_pred[1:] == ref_vis[1:]).ravel()


def gate(dev: dict, bf16: dict) -> dict:
    """dev / bf16: {"median_px", "p95_px", "vis_agree"} against fp32, pooled over both sequences.
    PASS iff every row holds d_dev <= K * e_ref + floor; a missing or non-finite value fails its row."""
    rows = {}
    for name, floor, dist in (("median_px", FLOOR_PX, lambda v: v), ("p95_px", FLOOR_PX, lambda v: v),
                              ("vis_agree", FLOOR_AGREE, lambda v: max(0.0, 1.0 - v))):
        e_ref, d_dev = dist(bf16[name]), dist(dev[name])
        bound = K * e_ref + floor
        ok = bool(np.isfinite(e_ref) and np.isfinite(d_dev) and d_dev <= bound)
        rows[name] = {"d_dev": d_dev, "e_ref": e_ref, "bound": bound, "verdict": "PASS" if ok else "FAIL"}
    return {"rows": rows, "verdict": "PASS" if all(r["verdict"] == "PASS" for r in rows.values()) else "FAIL"}
