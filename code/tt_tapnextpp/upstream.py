"""The upstream TAPNext++ code and checkpoint, the fp32 CPU reference of this port.

Upstream: google-deepmind/tapnet (tapnet/tapnext, tapnet/tapnextpp/votsp2026), Apache-2.0. The source tree and the
checkpoint are not part of this repository; their locations come from the environment, defaulting to a data
folder under the home folder:

    TAPNEXTPP_SRC   the tapnet checkout (the folder that holds the `tapnet` package)
    TAPNEXTPP_CKPT  the Lightning checkpoint (`state_dict` keys prefixed "tapnext.")
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch

from .arch import IMAGE

SRC_ENV, CKPT_ENV = "TAPNEXTPP_SRC", "TAPNEXTPP_CKPT"
PREFIX = "tapnext."


def src_dir() -> Path:
    return Path(os.environ.get(SRC_ENV) or Path.home() / "data/tapnextpp-p150/src/tapnet")


def ckpt_path() -> Path:
    return Path(os.environ.get(CKPT_ENV) or Path.home() / "data/tapnextpp-p150/ckpt/tapnextpp_ckpt.pt")


def available() -> bool:
    return (src_dir() / "tapnet/tapnext/tapnext_torch.py").is_file()


def modules():
    """(tapnext_torch, tapnext_lru_modules, votsp2026.model, votsp2026.utils) from the upstream checkout."""
    src = str(src_dir())
    if not available():
        raise FileNotFoundError(f"no tapnet checkout at {src} (set {SRC_ENV})")
    if src not in sys.path:
        sys.path.insert(0, src)
    names = ("tapnet.tapnext.tapnext_torch", "tapnet.tapnext.tapnext_lru_modules",
             "tapnet.tapnextpp.votsp2026.model", "tapnet.tapnextpp.votsp2026.utils")
    return tuple(importlib.import_module(n) for n in names)


def state_dict(path: Path | None = None) -> dict[str, torch.Tensor]:
    """The model weights with the Lightning prefix removed, memory-mapped (optimizer states are never read)."""
    ck = torch.load(path or ckpt_path(), map_location="cpu", weights_only=True, mmap=True)
    return {k.removeprefix(PREFIX): v for k, v in ck["state_dict"].items()}


def load_tapnext(path: Path | None = None):
    """The upstream TAPNext in fp32, eval mode, weights from the checkpoint."""
    tnt = modules()[0]
    net = tnt.TAPNext(image_size=(IMAGE, IMAGE))
    net.load_state_dict(state_dict(path))
    return net.eval()


def wrapper(net, device: str = "cpu"):
    """The upstream TAPNextPP frame-by-frame wrapper around `net`."""
    return modules()[2].TAPNextPP(net, torch.device(device))
