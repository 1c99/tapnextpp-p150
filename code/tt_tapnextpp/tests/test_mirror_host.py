"""The host mirror of the device math against the upstream TRecViT block, four online steps (no card, no checkpoint:
random weights). Skipped where the upstream tapnet checkout is absent (TAPNEXTPP_SRC)."""

import pytest
import torch

from tt_tapnextpp import mirror, upstream
from tt_tapnextpp.weights import block_tensors

pytestmark = pytest.mark.skipif(not upstream.available(), reason="no upstream tapnet checkout")


def random_block(width=96, heads=12):
    tnt = upstream.modules()[0]
    blk = tnt.TRecViTBlock(depth=12, width=width, num_heads=heads, lru_width=width, dtype=torch.float32, device=None)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in blk.parameters():
            p.copy_(0.2 * torch.randn(p.shape, generator=g))
    return blk.eval()


def test_mirror_matches_upstream_over_four_steps():
    blk = random_block()
    g, v = block_tensors(blk.state_dict())
    n, d = 40, 96
    gen = torch.Generator().manual_seed(1)
    st, cache = mirror.State.zeros(n, d), None
    for f in range(5):
        x = torch.randn(n, d, generator=gen)
        with torch.no_grad():
            ref, cache = blk(x[None, None], cache=cache)
        got, st = mirror.block_step(g, v, x, st, first=f == 0)
        torch.testing.assert_close(got, ref[0, 0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(st.h, cache.rg_lru_state, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(st.conv.permute(1, 0, 2), cache.conv1d_state, rtol=1e-5, atol=1e-6)
