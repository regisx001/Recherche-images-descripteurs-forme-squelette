"""Chargement et pretraitement des silhouettes binaires."""

from pathlib import Path

import numpy as np
from PIL import Image


def load_mask(path: str | Path, margin: int = 8) -> np.ndarray:
    """Return a white-on-black mask: threshold at 128, background polarity
    inferred from the image border, cropped to the foreground plus margin."""
    gray = np.asarray(Image.open(path).convert("L"))
    light = gray >= 128
    border = np.concatenate((light[0], light[-1], light[:, 0], light[:, -1]))
    foreground = ~light if border.mean() > 0.5 else light
    rows, cols = np.nonzero(foreground)
    if rows.size == 0:
        raise ValueError(f"no silhouette found in {path}")
    crop = foreground[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    return np.pad(crop.astype(np.uint8) * 255, margin)
