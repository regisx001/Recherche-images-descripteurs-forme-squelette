"""Evaluation: P@K, R@K, F1@K et mAP pour A/B/C x euclidean/manhattan."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .features import ARCHIVE, ROOT
from .search import METRICS, REPS, distance

KS = (5, 10, 15)
OUT = ROOT / "results" / "evaluation.csv"


def category(name: str) -> str:
    """Extrait la catégorie d'un nom de fichier (ex: 'apple-3.jpg' -> 'apple')."""
    return Path(name).stem.rsplit("-", 1)[0]


def ap(relevance: list[bool]) -> float:
    """Average Precision : moyenne des précisions aux rangs des documents pertinents."""
    cum = np.cumsum(relevance)
    ranks = np.flatnonzero(relevance) + 1
    return float(np.mean(cum[ranks - 1] / ranks))


def main() -> None:
    # Chargement de l'index et des vecteurs
    with np.load(ARCHIVE) as z:
        names = z["names"].tolist()
        vecs = {r: z[r] for r in REPS}
    labels = [category(n) for n in names]
    counts = Counter(labels)
    rows = []
    # Évaluation croisée : chaque métrique x chaque représentation
    for metric in METRICS:
        for rep in REPS:
            per_k = {k: [] for k in KS}
            maps = []
            # Chaque image sert de requête à tour de rôle
            for i, q in enumerate(names):
                rel_total = counts[labels[i]] - 1
                if rel_total == 0:
                    continue  # catégorie singleton (ex: 'car') : exclue des moyennes
                # Classement complet sans la requête elle-même
                scores = distance(vecs[rep][i], vecs[rep], metric)
                order = sorted((j for j in range(len(names)) if j != i),
                               key=lambda j: (scores[j], names[j]))
                rel = [labels[j] == labels[i] for j in order]
                maps.append(ap(rel))
                # P@K, R@K, F1@K pour chaque cutoff
                for k in KS:
                    hits = sum(rel[:k])
                    per_k[k].append((hits / k, hits / rel_total, 2 * hits / (k + rel_total)))
            for k in KS:
                p, r, f = np.mean(per_k[k], axis=0)
                rows.append((metric, rep, k, len(per_k[k]), p, r, f, np.mean(maps)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("metric", "rep", "k", "queries", "precision", "recall", "f1", "map"))
        w.writerows(rows)
    for metric, rep, k, n, p, r, f1, m in rows:
        print(f"{metric:10s} {rep} K={k:2d} n={n}  P={p:.4f} R={r:.4f} F1={f1:.4f} mAP={m:.4f}")


if __name__ == "__main__":
    main()
