"""Host (torch only) weight layout of one TRecViT block for the device. Every tensor is fp32; the port rounds it once
when it uploads it. Keys of the input dict are those of `TRecViTBlock.state_dict()` (the checkpoint key after
"blocks.<i>.").

Griffin residual block, online (one step):
  rms1      temporal_pre_norm.scale + 1 (RMSNorm multiplies by scale + 1)
  y_w/y_b   linear_y, (in, out)        -> tanh GELU, the gate branch
  x_w/x_b   linear_x, (in, out)        -> causal conv1d input
  conv_w    conv_1d.w (4, D): row 0 multiplies the oldest of the 4 inputs, row 3 the current one; conv_b
  gx_w/gx_b rg_lru.input_gate as one dense (D, D) block-diagonal matrix: 12 blocks of 64 x 64, zeros elsewhere.
            BlockDiagonalLinear computes y[h, j] = sum_i x[h, i] w[h, i, j] + b[h, j], so block h of the dense
            (in, out) matrix is w[h] as stored. The zeros add exact zeros to every dot product.
  ga_w/ga_b rg_lru.a_gate, the same way
  a_coef    -8 * softplus(a_param): log a = gate_a * a_coef. A constant of the weights, so it is formed once here in
            fp32 rather than on every frame.
  out_w/b   linear_out
  rms2      channel_pre_norm.scale + 1
  up0/up1   mlp_block.ffw_up.w[0] / [1] (already (in, out)) and their biases: gelu_tanh(up0) * up1
  down_w/b  mlp_block.ffw_down
ViT encoder block (torchvision): norm1/norm2 = ln_1/ln_2, qkv = self_attention.in_proj (q | k | v on the output
axis, heads in order inside each), proj = out_proj, fc1/fc2 = mlp.0/mlp.3. Names follow tt_med_common.vit.ViTBlock.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .arch import LRU_C

GRIFFIN = "ssm_block."
VIT = "vit_block."


def t(w: torch.Tensor) -> torch.Tensor:
    """nn.Linear (out, in) -> (in, out), contiguous fp32."""
    return w.detach().float().t().contiguous()


def f(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().clone()


def block_diag(w: torch.Tensor) -> torch.Tensor:
    """(H, b, b) blocks -> (H * b, H * b) dense block-diagonal matrix in the same (in, out) orientation."""
    return torch.block_diag(*w.detach().float())


def griffin_tensors(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    g = lambda k: sd[GRIFFIN + k]
    rb = "recurrent_block."
    up_w, up_b = g("mlp_block.ffw_up.w"), g("mlp_block.ffw_up.b")
    return {
        "rms1": f(g("temporal_pre_norm.scale")) + 1,
        "y_w": t(g(rb + "linear_y.weight")), "y_b": f(g(rb + "linear_y.bias")),
        "x_w": t(g(rb + "linear_x.weight")), "x_b": f(g(rb + "linear_x.bias")),
        "conv_w": f(g(rb + "conv_1d.w")), "conv_b": f(g(rb + "conv_1d.b")),
        "gx_w": block_diag(g(rb + "rg_lru.input_gate.w")), "gx_b": f(g(rb + "rg_lru.input_gate.b")).reshape(-1),
        "ga_w": block_diag(g(rb + "rg_lru.a_gate.w")), "ga_b": f(g(rb + "rg_lru.a_gate.b")).reshape(-1),
        "a_coef": LRU_C * F.softplus(f(g(rb + "rg_lru.a_param"))),
        "out_w": t(g(rb + "linear_out.weight")), "out_b": f(g(rb + "linear_out.bias")),
        "rms2": f(g("channel_pre_norm.scale")) + 1,
        "up0_w": f(up_w[0]), "up0_b": f(up_b[0]).reshape(-1),
        "up1_w": f(up_w[1]), "up1_b": f(up_b[1]).reshape(-1),
        "down_w": t(g("mlp_block.ffw_down.weight")), "down_b": f(g("mlp_block.ffw_down.bias")),
    }


def vit_tensors(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    g = lambda k: sd[VIT + k]
    return {
        "norm1_w": f(g("ln_1.weight")), "norm1_b": f(g("ln_1.bias")),
        "qkv_w": t(g("self_attention.in_proj_weight")), "qkv_b": f(g("self_attention.in_proj_bias")),
        "proj_w": t(g("self_attention.out_proj.weight")), "proj_b": f(g("self_attention.out_proj.bias")),
        "norm2_w": f(g("ln_2.weight")), "norm2_b": f(g("ln_2.bias")),
        "fc1_w": t(g("mlp.0.weight")), "fc1_b": f(g("mlp.0.bias")),
        "fc2_w": t(g("mlp.3.weight")), "fc2_b": f(g("mlp.3.bias")),
    }


def block_tensors(sd: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return griffin_tensors(sd), vit_tensors(sd)
