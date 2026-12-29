"""TAPNext++ shapes and constants (tapnet/tapnext/tapnext_torch.py, tapnext_lru_modules.py, Apache-2.0).

Online tracking feeds one frame per call (t = 1). The token row of a frame is 1024 image tokens (a 32 x 32 grid of
8 x 8 patches of the 256 x 256 frame) followed by Q point tokens. Each of the 12 TRecViT blocks first runs a Griffin
residual block along time for every token on its own (its recurrent state is per token), then a ViT encoder block
across all 1024 + Q tokens of the frame.
"""

from __future__ import annotations

IMAGE = 256
PATCH = 8
GRID = IMAGE // PATCH  # 32
IMAGE_TOKENS = GRID * GRID  # 1024
WIDTH = 768
HEADS = 12
HEAD_DIM = WIDTH // HEADS  # 64
DEPTH = 12
MLP = 4 * WIDTH  # 3072, both the Griffin gated MLP and the ViT MLP
CONV_WIDTH = 4  # causal conv1d taps; the state holds the 3 previous inputs
RMS_EPS = 1e-6  # Griffin RMSNorm
VIT_LN_EPS = 1e-6  # torchvision EncoderBlock LayerNorm
FINAL_LN_EPS = 1e-5  # TAPNext.encoder_norm, nn.LayerNorm default
LRU_C = -8.0  # log a = LRU_C * gate_a * softplus(a_param)
COORD_BINS = 256  # coordinate head: 2 x 256 logits


def tokens(points: int) -> int:
    """Token count of one frame with `points` query points."""
    if points < 1:
        raise ValueError(f"points={points}: at least one query point")
    return IMAGE_TOKENS + points
