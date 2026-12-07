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
    """Extrait les vecteurs de forme (A) et de squelette (B) d'un masque."""
    return shape_vector(mask), skeleton_vector(mask)


def _hu_log(v: np.ndarray) -> np.ndarray:
    """Compression logarithmique signée des moments de Hu (indices 3+)."""
    out = v.copy()
    out[..., 3:] = np.sign(v[..., 3:]) * np.log10(1 + np.abs(v[..., 3:]) / HU_SCALE)
    return out


def _zscore(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardisation z-score colonne par colonne ; retourne (centré-réduit, moyenne, écart-type)."""
    mean, std = v.mean(axis=0), v.std(axis=0)
    # Évite la division par zéro pour les colonnes constantes
    scale = np.where(std > 0, std, 1.0)
    return (v - mean) / scale, mean, scale


def build(archive: Path = ARCHIVE, dataset: Path = DATASET) -> dict:
    """Extrait A/B/C pour chaque image ; sauvegarde les vecteurs standardisés dans `archive`."""
    paths = sorted(dataset.glob("*.jpg"))
    # Extraction des vecteurs bruts pour toutes les images du dataset
    a_raw, b_raw = map(np.stack, zip(*(extract(load_mask(p)) for p in paths)))
    # Compression log des moments de Hu puis standardisation de A ; standardisation de B
    a, a_mean, a_scale = _zscore(_hu_log(a_raw))
    b, b_mean, b_scale = _zscore(b_raw)
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Sauvegarde de l'index complet avec les paramètres de standardisation
    np.savez_compressed(archive, names=np.array([p.name for p in paths]),
                        A=a, B=b, C=np.concatenate([a, b], axis=1),
                        a_mean=a_mean, a_scale=a_scale, b_mean=b_mean, b_scale=b_scale)
    return {"names": [p.name for p in paths], "A": a, "B": b, "C": np.concatenate([a, b], axis=1)}
