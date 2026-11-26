"""Shared helpers: config loading, seeding, image ops, video saving."""
from __future__ import annotations

import ast
import copy
import os
import random
from typing import Any, Dict, List, Sequence

import numpy as np
import yaml


# ----------------------------------------------------------------------------- config
def _set_by_path(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def _parse_value(raw: str) -> Any:
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        if raw.lower() in ("true", "false"):
            return raw.lower() == "true"
        return raw


def load_config(path: str, overrides: Sequence[str] = ()) -> Dict[str, Any]:
    """Load a YAML config and apply ``key.sub=value`` overrides from the command line."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"Override must look like key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        _set_by_path(cfg, k.strip(), _parse_value(v.strip()))
    return cfg


def save_config(cfg: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# ----------------------------------------------------------------------------- misc
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(pref: str = "auto"):
    import torch

    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resize_frame(frame: np.ndarray, size: int) -> np.ndarray:
    """Resize an HxWx3 uint8 frame to size x size (bilinear)."""
    if frame.shape[0] == size and frame.shape[1] == size:
        return frame
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize((size, size), Image.BILINEAR))


def save_video(frames: List[np.ndarray], path: str, fps: int = 15) -> None:
    """Save a list of HxWx3 uint8 frames as .gif or .mp4 (by extension)."""
    import imageio

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    frames = [np.asarray(f, dtype=np.uint8) for f in frames]
    if path.endswith(".gif"):
        imageio.mimsave(path, frames, duration=1.0 / fps, loop=0)
    else:
        imageio.mimsave(path, frames, fps=fps)


def one_hot(index: int, n: int) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    v[int(index)] = 1.0
    return v
