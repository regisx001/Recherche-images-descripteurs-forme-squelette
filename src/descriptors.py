"""Descripteurs de forme/contour et de squelette pour un masque binaire."""

from math import hypot

import cv2
import numpy as np

# --- Forme et contour (10 valeurs) -------------------------------------------

def shape_vector(mask: np.ndarray) -> np.ndarray:
    """[area_ratio, perim_norm, circularity, hu_1..hu_7]."""
    fg = mask != 0
    area = int(fg.sum())
    if area == 0:
        return np.zeros(10)
    rows, cols = np.nonzero(fg)
    box = (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)
    padded = np.pad(fg, 1)
    perim = int(np.count_nonzero(padded[:, 1:] != padded[:, :-1])
                + np.count_nonzero(padded[1:, :] != padded[:-1, :]))
    hu = cv2.HuMoments(cv2.moments(fg.astype(np.uint8), binaryImage=True)).ravel()
    return np.array([
        area / box,
        perim / np.sqrt(area) if area else 0.0,
        4 * np.pi * area / perim**2 if perim else 0.0,
        *hu,
    ])

# --- Squelette (4 valeurs) ----------------------------------------------------

def skeletonize(mask: np.ndarray) -> np.ndarray:
    padded = np.pad((mask != 0).astype(np.uint8) * 255, 1)
    thinned = cv2.ximgproc.thinning(padded, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    return thinned[1:-1, 1:-1] != 0


def _graph(skel: np.ndarray) -> dict:
    """Adjacency dict pixel -> {neighbor: euclidean weight}, plus junction groups."""
    pixels = {tuple(p) for p in np.argwhere(skel).tolist()}
    adj = {p: {} for p in pixels}
    for r, c in sorted(pixels):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            q = (r + dr, c + dc)
            if q in pixels:
                adj[(r, c)][q] = hypot(dr, dc)
                adj[q][(r, c)] = hypot(dr, dc)
    junctions = _cluster({p for p, n in adj.items() if len(n) >= 3})
    return {"adj": adj, "junctions": junctions}


def _cluster(candidates: set) -> dict:
    """Group spatially adjacent junction pixels into single nodes."""
    groups, queue = {}, list(sorted(candidates))
    for seed in queue:
        if seed in groups:
            continue
        gid, stack = len(groups), [seed]
        groups[seed] = gid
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
    total = sum(w for n in adj.values() for w in n.values()) / 2
    endpoints = sum(len(n) == 1 for n in adj.values())
    n_junctions = len(set(junctions.values()))
    # Branch = maximal path of degree-2 pixels between endpoints/junctions.
    seen, lengths = set(), []
    for start in adj:
        for end, w in adj[start].items():
            edge = frozenset((start, end))
            if edge in seen:
                continue
            seen.add(edge)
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
