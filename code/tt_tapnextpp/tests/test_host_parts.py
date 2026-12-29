"""The host parts of the step against the upstream forward (no card, no checkpoint: random weights). Skipped where
the upstream tapnet checkout is absent (TAPNEXTPP_SRC)."""

import pytest
import torch

from tt_tapnextpp import host, upstream

pytestmark = pytest.mark.skipif(not upstream.available(), reason="no upstream tapnet checkout")


@pytest.fixture(scope="module")
def net():
    tnt = upstream.modules()[0]
    n = tnt.TAPNext(image_size=(256, 256), depth=1)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in n.named_parameters():
            p.copy_(0.1 * torch.randn(p.shape, generator=g))
    return n.eval()


def queries(n=10):
    g = torch.Generator().manual_seed(1)
    q = torch.zeros(1, n, 3)
    q[0, :, 1:] = torch.rand(n, 2, generator=g) * 255
    return q


@pytest.mark.parametrize("step", [0, 1, 2, 7])
def test_point_tokens_bit_exact(net, step):
    q = queries()
    qp = torch.cat([q[..., :1] - step, q[..., 1:]], dim=-1)
    ref = net.embed_queries(1, qp)[0, 0]
    got = host.point_tokens(net, q, step)
    assert got.shape == ref.shape and torch.equal(got, ref)


def test_late_queries_take_the_upstream_path(net):
    q = queries()
    q[0, 3, 0] = 5  # a query given on frame 5
    for step in (1, 5, 6):
        qp = torch.cat([q[..., :1] - step, q[..., 1:]], dim=-1)
        assert torch.equal(host.point_tokens(net, q, step), net.embed_queries(1, qp)[0, 0])


def test_video_tokens_match_forward(net):
    g = torch.Generator().manual_seed(2)
    video = torch.rand(1, 1, 256, 256, 3, generator=g) * 2 - 1
    x = net.lin_proj(video[:, 0].permute(0, 3, 1, 2))
    ref = x.permute(0, 2, 3, 1).reshape(1, 1024, -1) + net._video_pos_emb(32, 32)[0]
    torch.testing.assert_close(host.video_tokens(net, video), ref[0], rtol=0, atol=0)
