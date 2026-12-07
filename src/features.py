"""Construction et sauvegarde des vecteurs de caracteristiques A/B/C."""

from pathlib import Path

import numpy as np

from .descriptors import shape_vector, skeleton_vector
from .preprocess import load_mask

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "Formes"
ARCHIVE = ROOT / "results" / "features.npz"
HU_SCALE = 1e-16


def extract(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return shape_vector(mask), skeleton_vector(mask)


def _hu_log(v: np.ndarray) -> np.ndarray:
    out = v.copy()
    out[..., 3:] = np.sign(v[..., 3:]) * np.log10(1 + np.abs(v[..., 3:]) / HU_SCALE)
    return out


def _zscore(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = v.mean(axis=0), v.std(axis=0)
    scale = np.where(std > 0, std, 1.0)
    return (v - mean) / scale, mean, scale


def build(archive: Path = ARCHIVE, dataset: Path = DATASET) -> dict:
    """Extract A/B/C for every image; save standardized vectors to `archive`."""
    paths = sorted(dataset.glob("*.jpg"))
    a_raw, b_raw = map(np.stack, zip(*(extract(load_mask(p)) for p in paths)))
    a, a_mean, a_scale = _zscore(_hu_log(a_raw))
    b, b_mean, b_scale = _zscore(b_raw)
    archive.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, names=np.array([p.name for p in paths]),
                        A=a, B=b, C=np.concatenate([a, b], axis=1),
                        a_mean=a_mean, a_scale=a_scale, b_mean=b_mean, b_scale=b_scale)
    return {"names": [p.name for p in paths], "A": a, "B": b, "C": np.concatenate([a, b], axis=1)}
