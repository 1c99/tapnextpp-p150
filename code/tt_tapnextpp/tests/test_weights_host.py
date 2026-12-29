"""Host checks of the weight layout (no card, no upstream checkout, no checkpoint)."""

import torch

from tt_tapnextpp.arch import tokens
from tt_tapnextpp.weights import block_diag, griffin_tensors, t


def test_block_diag_matches_block_diagonal_linear():
    g = torch.Generator().manual_seed(0)
    w, b = torch.randn(12, 64, 64, generator=g), torch.randn(12, 64, generator=g)
    x = torch.randn(7, 768, generator=g)
    # tapnext_lru_modules.BlockDiagonalLinear.forward, written out
    ref = (torch.einsum("... h i, h i j -> ... h j", x.reshape(7, 12, 64), w) + b).reshape(7, 768)
    got = x @ block_diag(w) + b.reshape(-1)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    dense = block_diag(w)
    assert dense.shape == (768, 768)
    off = dense.clone()
    for h in range(12):
        off[h * 64:(h + 1) * 64, h * 64:(h + 1) * 64] = 0
    assert off.abs().max() == 0


def test_linear_transpose():
    w = torch.arange(6.0).reshape(2, 3)
    x = torch.ones(1, 3)
    torch.testing.assert_close(x @ t(w), torch.nn.functional.linear(x, w))


def test_griffin_constants():
    d = 8
    sd = {}
    pre = "ssm_block."
    rb = pre + "recurrent_block."
    for k in ("linear_y", "linear_x", "linear_out"):
        sd[f"{rb}{k}.weight"], sd[f"{rb}{k}.bias"] = torch.randn(d, d), torch.randn(d)
    sd[rb + "conv_1d.w"], sd[rb + "conv_1d.b"] = torch.randn(4, d), torch.randn(d)
    sd[rb + "rg_lru.a_param"] = torch.randn(d)
    for k in ("input_gate", "a_gate"):
        sd[f"{rb}rg_lru.{k}.w"], sd[f"{rb}rg_lru.{k}.b"] = torch.randn(2, 4, 4), torch.randn(2, 4)
    sd[pre + "temporal_pre_norm.scale"], sd[pre + "channel_pre_norm.scale"] = torch.randn(d), torch.randn(d)
    sd[pre + "mlp_block.ffw_up.w"], sd[pre + "mlp_block.ffw_up.b"] = torch.randn(2, d, 32), torch.randn(2, 1, 1, 32)
    sd[pre + "mlp_block.ffw_down.weight"], sd[pre + "mlp_block.ffw_down.bias"] = torch.randn(d, 32), torch.randn(d)
    p = griffin_tensors(sd)
    torch.testing.assert_close(p["rms1"], sd[pre + "temporal_pre_norm.scale"] + 1)
    torch.testing.assert_close(p["a_coef"], -8.0 * torch.nn.functional.softplus(sd[rb + "rg_lru.a_param"]))
    assert (p["a_coef"] < 0).all()
    assert p["up0_w"].shape == (d, 32) and p["up1_b"].shape == (32,)


def test_tokens():
    assert tokens(144) == 1168
