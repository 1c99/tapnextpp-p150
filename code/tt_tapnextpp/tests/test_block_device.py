"""Device regression check of one TRecViT block over three frames against the upstream block in fp32 (needs ttnn, a
p150 and the checkpoint). The bound, PCC >= 0.9999 for the output and both states, sits below the M1 result of
2026-12-23 (PCC >= 0.99999 for blocks 0, 6 and 11, packaging/evidence/p150/wavefive-r7-9700x/m1/); it is a
regression check, not an accuracy claim."""

import pytest
import torch

from tt_tapnextpp import upstream
from tt_tapnextpp._vendor.tt_med_common.metrics import pcc
from tt_tapnextpp.arch import WIDTH

pytestmark = [pytest.mark.device,
              pytest.mark.skipif(not (upstream.available() and upstream.ckpt_path().is_file()),
                                 reason="no upstream checkout or checkpoint")]
MIN_PCC = 0.9999


def test_block0_three_frames():
    ttnn = pytest.importorskip("ttnn")
    from tt_tapnextpp._vendor.tt_med_common.device import open_p150
    from tt_tapnextpp.tt.block import BlockState, TRecViTStep, upload_griffin, upload_vit
    from tt_tapnextpp.tt.profiles import PROFILES
    from tt_tapnextpp.weights import block_tensors

    torch.set_num_threads(4)
    blk = upstream.load_tapnext().blocks[0]
    n = 1024 + 64
    g = torch.Generator().manual_seed(0)
    xs = [torch.randn(n, WIDTH, generator=g) for _ in range(3)]
    prof = PROFILES["accurate"]
    with open_p150() as dev:
        step = TRecViTStep(dev, n, prof)
        gw, vw = block_tensors(blk.state_dict())
        gd, vd = upload_griffin(dev, gw, prof), upload_vit(dev, vw, prof)
        st, cache = BlockState(dev, n), None
        for f, x in enumerate(xs):
            with torch.no_grad():
                ref, cache = blk(x[None, None], cache=cache)
            xd = ttnn.from_torch(x[None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            y = ttnn.to_torch(step(gd, vd, xd, st, first=f == 0)).float().reshape(n, WIDTH)
            s = st.to_host()
            assert pcc(ref[0, 0], y) >= MIN_PCC
            assert pcc(cache.rg_lru_state, s["h"]) >= MIN_PCC
            assert pcc(cache.conv1d_state, torch.stack([s["s0"], s["s1"], s["s2"]], dim=1)) >= MIN_PCC
