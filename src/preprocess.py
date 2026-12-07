"""Chargement et pretraitement des silhouettes binaires."""

from pathlib import Path

import numpy as np
from PIL import Image


def load_mask(path: str | Path, margin: int = 8) -> np.ndarray:
    """Retourne un masque blanc-sur-noir : seuillage à 128, polarité du fond
    déduite de la bordure de l'image, recadrage sur le premier plan + marge."""
    # Conversion en niveaux de gris
    gray = np.asarray(Image.open(path).convert("L"))
    # Pixels clairs (>= 128) candidats
    light = gray >= 128
    # La bordure nous dit si le fond est clair ou sombre
    border = np.concatenate((light[0], light[-1], light[:, 0], light[:, -1]))
    # Si la bordure est majoritairement claire, le fond est clair -> on inverse
    foreground = ~light if border.mean() > 0.5 else light
    # Coordonnées du premier plan
    rows, cols = np.nonzero(foreground)
    if rows.size == 0:
        raise ValueError(f"aucune silhouette trouvée dans {path}")
    # Recadrage sur la boîte englobante du premier plan
    crop = foreground[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    # Ajout d'une marge et conversion en 0/255
    return np.pad(crop.astype(np.uint8) * 255, margin)
