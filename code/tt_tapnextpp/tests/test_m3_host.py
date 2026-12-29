"""Host checks of the M3 protocol and gate (no card)."""

import math

import numpy as np
import pytest

from tt_tapnextpp import m3


def test_gate_constants_are_the_registered_ones():
    # GATES.md fixes these before the measured run; this test fails if anyone edits them.
    assert (m3.K, m3.FLOOR_PX, m3.FLOOR_AGREE) == (1.5, 0.1, 1e-3)
    assert m3.FRAMES == 60 and m3.STARTS == (("frame0", 0), ("frame200", 200)) and m3.GRID_N == 12


def test_gate_rule():
    bf = {"median_px": 0.02, "p95_px": 0.10, "vis_agree": 0.998}
    ok = {"median_px": 0.12, "p95_px": 0.24, "vis_agree": 0.9965}
    g = m3.gate(ok, bf)
    assert g["verdict"] == "PASS"
    assert math.isclose(g["rows"]["median_px"]["bound"], 1.5 * 0.02 + 0.1)
    assert math.isclose(g["rows"]["vis_agree"]["bound"], 1.5 * 0.002 + 1e-3)
    assert m3.gate({**ok, "p95_px": 0.26}, bf)["verdict"] == "FAIL"
    assert m3.gate({**ok, "vis_agree": 0.9955}, bf)["verdict"] == "FAIL"
    assert m3.gate({**ok, "median_px": float("nan")}, bf)["verdict"] == "FAIL"


def test_model_px_scale():
    d = np.array([[640 / 256, 0.0], [0.0, 480 / 256]])
    np.testing.assert_allclose(m3.model_px(d, 640, 480), [1.0, 1.0])


def test_truth_inverts_the_motion():
    w, h = 640, 480
    q = m3.queries(w, h)
    assert q.shape == (144, 2)
    for t in (1, 17, 59):
        g = q.copy()
        for _ in range(60):
            g = g - (m3.back(t, g, w, h) - q) * .8
        assert np.abs(m3.back(t, g, w, h) - q).max() < .5


def test_sequence_shapes():
    pytest.importorskip("cv2")
    f0 = np.random.default_rng(1).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    frames, truth, vis, q = m3.make_sequence(f0, frames=3)
    assert frames.shape == (3, 48, 64, 3) and frames.dtype == np.uint8
    assert truth.shape == (3, 144, 2) and vis.shape == (3, 144) and q.shape == (144, 2)
    np.testing.assert_allclose(truth[0], q)
