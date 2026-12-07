"""Recherche d'images similaires: python -m src.search <requete> [options]."""

import argparse
from pathlib import Path

import numpy as np

from .features import ARCHIVE, ROOT, build, extract, _hu_log
from .preprocess import load_mask

DATASET = ROOT / "dataset" / "Formes"
METRICS = ("euclidean", "manhattan")
REPS = ("A", "B", "C")


def distance(q: np.ndarray, v: np.ndarray, metric: str) -> np.ndarray:
    d = v - q
    if metric == "euclidean":
        return np.sqrt((d**2).sum(axis=1))
    if metric == "manhattan":
        return np.abs(d).sum(axis=1)
    raise ValueError(f"unknown metric {metric}")


def rank(query: str, rep: str = "C", metric: str = "euclidean", k: int = 5,
         archive: Path = ARCHIVE) -> list[tuple[str, float]]:
    """Return the k closest dataset images to `query` (filename or path)."""
    with np.load(archive) as z:
        names = z["names"].tolist()
        vecs = {r: z[r] for r in REPS}
        params = {r: (z[f"{r.lower()}_mean"], z[f"{r.lower()}_scale"]) for r in ("A", "B")}
    qpath = Path(query)
    if qpath.name in names and not qpath.is_file():
        qpath = DATASET / qpath.name
    if qpath.parent.resolve() == DATASET.resolve() and qpath.name in names:
        qv = {r: vecs[r][names.index(qpath.name)] for r in REPS}
        excluded = qpath.name
    else:
        a, b = extract(load_mask(qpath))
        qv = {"A": ((_hu_log(a[None]) - params["A"][0]) / params["A"][1])[0],
              "B": ((b[None] - params["B"][0]) / params["B"][1])[0]}
        qv["C"] = np.concatenate([qv["A"], qv["B"]])
        excluded = None
    scores = distance(qv[rep], vecs[rep], metric)
    out = sorted(((n, float(s)) for n, s in zip(names, scores) if n != excluded),
                 key=lambda t: (t[1], t[0]))
    return out[:k]


def main() -> None:
    p = argparse.ArgumentParser(description="Recherche d'images par descripteurs de forme")
    p.add_argument("query", help="nom de fichier du dataset ou chemin d'image")
    p.add_argument("--rep", choices=REPS, default="C", help="vecteur A/B/C")
    p.add_argument("--metric", choices=METRICS, default="euclidean")
    p.add_argument("-k", type=int, default=5)
    args = p.parse_args()
    if not ARCHIVE.exists():
        build()
    print(f"requete={args.query} vecteur={args.rep} distance={args.metric}")
    for i, (name, dist) in enumerate(rank(args.query, args.rep, args.metric, args.k), 1):
        print(f"{i:3d}  {name:24s}  {dist:.6f}")


if __name__ == "__main__":
    main()
