"""One online step of a TRecViT block in TTNN: the Griffin residual block for every token, then the ViT encoder block
(tt_med_common.vit.ViTBlock with an fp32 residual) over all tokens. `mirror.py` is the same math on the host.

Dtypes: the token tensor x (1, N, D) is fp32. Matmul inputs are bf16 (typecast after each norm), weights per the
profile, accumulation fp32. The conv1d, the gates' sigmoid, a = exp(gate_a * a_coef), sqrt(1 - a^2) and the
recurrence h = a * h + x run in fp32, and the state `h` and the three conv inputs stay fp32 on the device.

State tensors are allocated once per block and updated in place with ttnn.copy, so their device addresses never move
and the steady-state step can be captured as one metal trace.
"""

from __future__ import annotations

import ttnn

from .._vendor.tt_med_common.vit import Profile, ViTBlock, ViTSpec, kernel_config
from ..arch import HEAD_DIM, HEADS, RMS_EPS, VIT_LN_EPS, WIDTH

ROW_VECTORS = ("rms1", "rms2", "conv_b", "a_coef", "conv0", "conv1", "conv2", "conv3")
FP32_ROWS = ("conv_b", "a_coef", "conv0", "conv1", "conv2", "conv3")  # operands of the fp32 elementwise math
MATMULS = ("y_w", "x_w", "gx_w", "ga_w", "out_w", "up0_w", "up1_w", "down_w")
VIT_MATMULS = ("qkv_w", "proj_w", "fc1_w", "fc2_w")


def vit_spec(tokens: int, sdpa_q_chunk: int | None = None) -> ViTSpec:
    """SDPA in 128-token k chunks (this fixes the online-softmax order); `sdpa_q_chunk` sets the q chunk at batch 1,
    which only changes how the work is spread over the cores."""
    return ViTSpec(heads=HEADS, head_dim=HEAD_DIM, ln_eps=VIT_LN_EPS, tokens=tokens, residual="float32",
                   sdpa_chunk=128, sdpa_q_chunks=((1, sdpa_q_chunk),) if sdpa_q_chunk else ())


class BlockState:
    """Device state of one block: h and the conv history s0 (oldest), s1, s2, each (1, N, D) fp32."""

    NAMES = ("h", "s0", "s1", "s2")

    def __init__(self, device, tokens: int):
        import torch

        z = torch.zeros(1, tokens, WIDTH)
        for n in self.NAMES:
            setattr(self, n, ttnn.from_torch(z, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device))

    def to_host(self) -> dict:
        return {n: ttnn.to_torch(getattr(self, n)).float().reshape(-1, WIDTH) for n in self.NAMES}

    def zero_(self, zeros) -> None:
        for n in self.NAMES:
            ttnn.copy(zeros, getattr(self, n))

    def deallocate(self) -> None:
        for n in self.NAMES:
            ttnn.deallocate(getattr(self, n))


def upload_griffin(device, p: dict, profile: Profile) -> dict:
    """Host `weights.griffin_tensors` -> device tensors: matmul weights 2-D (in, out) in the profile dtype, biases and
    norm scales as (1, D) rows, conv taps split into four rows."""
    import torch

    rows = dict(p)
    for k in range(4):
        rows[f"conv{k}"] = p["conv_w"][k]
    del rows["conv_w"]
    out = {}
    for name, v in rows.items():
        if name in MATMULS:
            dtype = getattr(ttnn, profile.dtype_of(name))
        elif name in FP32_ROWS:
            dtype = ttnn.float32
        else:
            dtype = ttnn.bfloat16
        v = v if v.dim() > 1 else v.reshape(1, -1)
        if name in FP32_ROWS:
            v = v.reshape(1, 1, -1)  # broadcast rows of the (1, N, D) fp32 math
        out[name] = ttnn.from_torch(v.to(torch.float32), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    return out


def upload_vit(device, p: dict, profile: Profile) -> dict:
    return {k: ttnn.from_torch(v if v.dim() > 1 else v.reshape(1, -1),
                               dtype=getattr(ttnn, profile.dtype_of(k)) if k in VIT_MATMULS else ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, device=device)
            for k, v in p.items()}


class TRecViTStep:
    """The device ops of one block step for a fixed token count and profile."""

    def __init__(self, device, tokens: int, profile: Profile, inplace_h: bool = False,
                 sdpa_q_chunk: int | None = None):
        """inplace_h: the recurrence writes h straight into the state buffer (addcmul output_tensor) instead of into
        a new tensor and a copy. sdpa_q_chunk: see `vit_spec`. Neither changes a bit of the output (dev/ab_step.py);
        the defaults are the first version's ops, which tt/model.py STEP_DEFAULTS overrides."""
        self.device, self.tokens, self.profile = device, tokens, profile
        self.mm = kernel_config(profile.matmul)
        self.ln = kernel_config(profile.layernorm)
        self.inplace_h = inplace_h
        self.vit = ViTBlock(device, vit_spec(tokens, sdpa_q_chunk), profile)

    def linear(self, x, w, b, dtype):
        return ttnn.linear(x, w, bias=b, compute_kernel_config=self.mm, dtype=dtype)

    def rms_bf16(self, x, w):
        n = ttnn.rms_norm(x, weight=w, epsilon=RMS_EPS, compute_kernel_config=self.ln)
        nb = ttnn.typecast(n, ttnn.bfloat16)
        ttnn.deallocate(n)
        return nb

    def griffin(self, p: dict, x, st: BlockState, first: bool):
        """x (1, N, D) fp32, kept; returns the block's Griffin output (1, N, D) fp32 and updates `st` in place."""
        tt, f32, bf16 = ttnn, ttnn.float32, ttnn.bfloat16
        free = tt.deallocate
        n = self.rms_bf16(x, p["rms1"])
        y0 = self.linear(n, p["y_w"], p["y_b"], bf16)
        y = tt.gelu(y0, variant=tt.GeluVariant.Tanh)
        free(y0)
        xb = self.linear(n, p["x_w"], p["x_b"], f32)
        free(n)
        # causal conv1d over [s0, s1, s2, xb] (oldest first); on the first frame the history is zero
        c = tt.multiply(xb, p["conv3"], dtype=f32)
        c1 = tt.add(c, p["conv_b"], dtype=f32)
        free(c)
        c = c1
        if not first:
            for k, s in ((2, st.s2), (1, st.s1), (0, st.s0)):
                c1 = tt.addcmul(c, s, p[f"conv{k}"], value=1.0)
                free(c)
                c = c1
        cb = tt.typecast(c, bf16)
        gx0 = self.linear(cb, p["gx_w"], p["gx_b"], f32)
        ga0 = self.linear(cb, p["ga_w"], p["ga_b"], f32)
        free(cb)
        gx = tt.sigmoid_accurate(gx0)
        ga = tt.sigmoid_accurate(ga0)
        free(gx0)
        free(ga0)
        nx = tt.multiply(c, gx, dtype=f32)
        free(c)
        free(gx)
        if first:
            tt.copy(nx, st.h)
        else:
            la = tt.multiply(ga, p["a_coef"], dtype=f32)
            a = tt.exp(la)
            la2 = tt.multiply(la, 2.0, dtype=f32)
            free(la)
            a2 = tt.exp(la2)  # a^2 = exp(2 log a), as upstream forms it
            free(la2)
            m0 = tt.rsub(a2, 1.0)
            free(a2)
            m = tt.sqrt(m0)
            free(m0)
            nxm = tt.multiply(nx, m, dtype=f32)
            free(nx)
            free(m)
            nx = nxm
            if self.inplace_h:
                tt.addcmul(nx, a, st.h, value=1.0, output_tensor=st.h)
            else:
                h = tt.addcmul(nx, a, st.h, value=1.0)
                tt.copy(h, st.h)
                free(h)
            free(a)
        free(ga)
        free(nx)
        # conv history: s0 <- s1 <- s2 <- xb
        tt.copy(st.s1, st.s0)
        tt.copy(st.s2, st.s1)
        tt.copy(xb, st.s2)
        free(xb)
        hb = tt.typecast(st.h, bf16)
        r = tt.multiply(hb, y, dtype=bf16)
        free(hb)
        free(y)
        o = self.linear(r, p["out_w"], p["out_b"], bf16)
        free(r)
        res = tt.add(x, o, dtype=f32)
        free(o)
        n2 = self.rms_bf16(res, p["rms2"])
        u0 = self.linear(n2, p["up0_w"], p["up0_b"], bf16)
        g = self.linear(n2, p["up1_w"], p["up1_b"], bf16)
        free(n2)
        u = tt.gelu(u0, variant=tt.GeluVariant.Tanh)
        free(u0)
        act = tt.multiply(u, g, dtype=bf16)
        free(u)
        free(g)
        d = self.linear(act, p["down_w"], p["down_b"], bf16)
        free(act)
        out = tt.add(res, d, dtype=f32)
        free(res)
        free(d)
        return out

    def __call__(self, griffin: dict, vit: dict, x, st: BlockState, first: bool):
        """One block step; x is kept (the caller frees it)."""
        y = self.griffin(griffin, x, st, first)
        out = self.vit(vit, y)
        ttnn.deallocate(y)
        return out
