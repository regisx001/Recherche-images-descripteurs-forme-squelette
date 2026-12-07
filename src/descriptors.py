"""Descripteurs de forme/contour et de squelette pour un masque binaire."""

from math import hypot

import cv2
import numpy as np

# --- Forme et contour (10 valeurs) -------------------------------------------

def shape_vector(mask: np.ndarray) -> np.ndarray:
    """[area_ratio, perim_norm, circularity, hu_1..hu_7]."""
    # Pixels du premier plan (non nuls)
    fg = mask != 0
    area = int(fg.sum())
    if area == 0:
        return np.zeros(10)
    # Boîte englobante du premier plan
    rows, cols = np.nonzero(fg)
    box = (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)
    # Périmètre : comptage des transitions horizontalement et verticalement
    padded = np.pad(fg, 1)
    perim = int(np.count_nonzero(padded[:, 1:] != padded[:, :-1])
                + np.count_nonzero(padded[1:, :] != padded[:-1, :]))
    # 7 moments de Hu (invariants de translation/échelle/rotation)
    hu = cv2.HuMoments(cv2.moments(fg.astype(np.uint8), binaryImage=True)).ravel()
    return np.array([
        area / box,                                              # taux de remplissage de la boîte
        perim / np.sqrt(area) if area else 0.0,                  # périmètre normalisé
        4 * np.pi * area / perim**2 if perim else 0.0,           # circularité (1 = cercle parfait)
        *hu,                                                     # moments de Hu
    ])

# --- Squelette (4 valeurs) ----------------------------------------------------

def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Amincissement de Zhang-Suen sur le masque binaire."""
    # Marge de 1 px pour éviter les effets de bord pendant l'amincissement
    padded = np.pad((mask != 0).astype(np.uint8) * 255, 1)
    thinned = cv2.ximgproc.thinning(padded, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    # On retire la marge ajoutée
    return thinned[1:-1, 1:-1] != 0


def _graph(skel: np.ndarray) -> dict:
    """Dictionnaire d'adjacence pixel -> {voisin: poids euclidien}, plus groupes de jonctions."""
    pixels = {tuple(p) for p in np.argwhere(skel).tolist()}
    adj = {p: {} for p in pixels}
    # Connexion 8-connexe : voisins horizontaux, verticaux et diagonaux
    for r, c in sorted(pixels):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            q = (r + dr, c + dc)
            if q in pixels:
                adj[(r, c)][q] = hypot(dr, dc)
                adj[q][(r, c)] = hypot(dr, dc)
    # Jonctions = pixels de degré >= 3, regroupés s'ils sont adjacents
    junctions = _cluster({p for p, n in adj.items() if len(n) >= 3})
    return {"adj": adj, "junctions": junctions}


def _cluster(candidates: set) -> dict:
    """Regroupe les pixels de jonction spatialement adjacents en un seul nœud."""
    groups, queue = {}, list(sorted(candidates))
    for seed in queue:
        if seed in groups:
            continue
        gid, stack = len(groups), [seed]
        groups[seed] = gid
        # Parcours en profondeur pour regrouper tous les pixels connectés
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    q = (r + dr, c + dc)
                    if q in candidates and q not in groups:
                        groups[q] = gid
                        stack.append(q)
    return groups


def skeleton_vector(mask: np.ndarray) -> np.ndarray:
    """[total_length, endpoints, junctions, mean_branch_length]."""
    g = _graph(skeletonize(mask))
    adj, junctions = g["adj"], g["junctions"]
    # Longueur totale = somme des poids des arêtes (divisée par 2 car graphe non orienté)
    total = sum(w for n in adj.values() for w in n.values()) / 2
    # Points terminaux = pixels de degré 1
    endpoints = sum(len(n) == 1 for n in adj.values())
    # Nombre de jonctions = nombre de groupes de jonction distincts
    n_junctions = len(set(junctions.values()))
    # Branche = chemin maximal de pixels de degré 2 entre extrémités/jonctions
    seen, lengths = set(), []
    for start in adj:
        for end, w in adj[start].items():
            edge = frozenset((start, end))
            if edge in seen:
                continue
            seen.add(edge)
            # On étend la branche tant que le pixel courant est de degré 2
            length, prev, cur = w, start, end
            while len(adj[cur]) == 2:
                nxt = next(p for p in adj[cur] if p != prev)
                e = frozenset((cur, nxt))
                if e in seen:
                    break
                seen.add(e)
                length += adj[cur][nxt]
                prev, cur = cur, nxt
            lengths.append(length)
    return np.array([total, endpoints, n_junctions,
                     sum(lengths) / len(lengths) if lengths else 0.0])
