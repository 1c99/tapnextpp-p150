"""Precision profiles of the device graph. Strings, not ttnn enums, so the table imports on a host without ttnn.

accurate: bf16 matmul weights and inputs with HiFi4 and fp32 accumulation; the residual stream, the Griffin conv
          and gate math, and both recurrent states in fp32.
"""

from __future__ import annotations

from .._vendor.tt_med_common.vit import HIFI4_FP32, Profile

PROFILES = {
    "accurate": Profile("accurate", weight_dtype="bfloat16", matmul=HIFI4_FP32, layernorm=HIFI4_FP32, sdpa=HIFI4_FP32),
}
DEFAULT_PROFILE = "accurate"
