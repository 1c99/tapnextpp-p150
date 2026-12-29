"""The device graph's math on the host, in plain torch fp32, from the `weights` layout: one online step (t = 1) of a
TRecViT block. `tests/test_mirror_host.py` checks it against the upstream block, so the weight mapping and the op
order of the device code are tested without a card.

State per block and token: `h` (D,) the RG-LRU state, fp32 as upstream keeps it, and `conv` (3, N, D) the previous
three conv1d inputs, oldest first. The very first frame (`first=True`) is the upstream call without a cache: the
conv history is zeros and the RG-LRU skips its input normaliser sqrt(1 - a^2), so h = the gated input.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .arch import HEADS, RMS_EPS, VIT_LN_EPS, WIDTH


@dataclass
class State:
    h: torch.Tensor  # (N, D)
    conv: torch.Tensor  # (3, N, D), oldest first

    @classmethod
    def zeros(cls, n: int, d: int = WIDTH) -> "State":
        return cls(torch.zeros(n, d), torch.zeros(3, n, d))


def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS) * w


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def griffin_step(p: dict, x: torch.Tensor, st: State, first: bool) -> tuple[torch.Tensor, State]:
    """x (N, D) fp32 -> (N, D) and the new state."""
    n = rms(x, p["rms1"])
    y = gelu_tanh(n @ p["y_w"] + p["y_b"])
    xb = n @ p["x_w"] + p["x_b"]
    w = p["conv_w"]
    c = p["conv_b"] + w[3] * xb
    if not first:
        c = c + w[2] * st.conv[2] + w[1] * st.conv[1] + w[0] * st.conv[0]
    gx = torch.sigmoid(c @ p["gx_w"] + p["gx_b"])
    ga = torch.sigmoid(c @ p["ga_w"] + p["ga_b"])
    log_a = ga * p["a_coef"]
    a = torch.exp(log_a)
    nx = c * gx
    h = nx if first else a * st.h + nx * torch.sqrt(1 - torch.exp(2 * log_a))  # a^2 as upstream forms it
    res = x + (h * y) @ p["out_w"] + p["out_b"]
    n2 = rms(res, p["rms2"])
    u, g = n2 @ p["up0_w"] + p["up0_b"], n2 @ p["up1_w"] + p["up1_b"]
    out = res + (gelu_tanh(u) * g) @ p["down_w"] + p["down_b"]
    conv = torch.stack([st.conv[1], st.conv[2], xb]) if not first else torch.stack([torch.zeros_like(xb)] * 2 + [xb])
    return out, State(h, conv)


def vit_step(p: dict, x: torch.Tensor) -> torch.Tensor:
    """torchvision EncoderBlock on (N, D): pre-LN MHA and pre-LN MLP with exact GELU."""
    n, d = x.shape
    hd = d // HEADS
    h = F.layer_norm(x, (d,), p["norm1_w"], p["norm1_b"], VIT_LN_EPS)
    q, k, v = (h @ p["qkv_w"] + p["qkv_b"]).split(d, dim=-1)
    q, k, v = (z.reshape(n, HEADS, hd).transpose(0, 1) for z in (q, k, v))
    ctx = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(n, d)
    x = x + ctx @ p["proj_w"] + p["proj_b"]
    h = F.layer_norm(x, (d,), p["norm2_w"], p["norm2_b"], VIT_LN_EPS)
    return x + F.gelu(h @ p["fc1_w"] + p["fc1_b"]) @ p["fc2_w"] + p["fc2_b"]


def block_step(griffin: dict, vit: dict, x: torch.Tensor, st: State, first: bool) -> tuple[torch.Tensor, State]:
    y, st = griffin_step(griffin, x, st, first)
    return vit_step(vit, y), st
