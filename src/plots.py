"""Generate all figures for the report into results/plots/."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .descriptors import skeletonize
from .features import ARCHIVE, DATASET, ROOT
from .preprocess import load_mask
from .search import METRICS, REPS, distance

PLOTS = ROOT / "results" / "plots"
EXAMPLES = ["apple-1.jpg", "bat-1.jpg", "bell-10.jpg", "bird-1.jpg", "car-01.jpg"]


def category(name: str) -> str:
    """Extrait la catégorie d'un nom de fichier (ex: 'apple-1.jpg' -> 'apple')."""
    return Path(name).stem.rsplit("-", 1)[0]


def fig_dataset():
    """Mosaïque d'un échantillon du dataset (20 images, 10 catégories)."""
    names = sorted(p.name for p in DATASET.glob("*.jpg"))
    sample = [n for n in names if n.endswith(("-1.jpg", "-01.jpg", "-10.jpg"))][:20]
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    for ax, name in zip(axes.flat, sample):
        ax.imshow(Image.open(DATASET / name).convert("L"), cmap="gray")
        ax.set_title(category(name), fontsize=9)
        ax.axis("off")
    fig.suptitle("Echantillon du corpus Formes (180 images, 10 categories)")
    fig.tight_layout()
    fig.savefig(PLOTS / "dataset_mosaic.png", dpi=150)
    plt.close(fig)


def fig_preprocessing():
    """Comparaison image brute / masque binaire pour 4 exemples."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
    for col, name in enumerate(["apple-1.jpg", "bat-1.jpg", "bell-10.jpg", "car-01.jpg"]):
        raw = np.asarray(Image.open(DATASET / name).convert("L"))
        mask = load_mask(DATASET / name)
        axes[0, col].imshow(raw, cmap="gray")
        axes[0, col].set_title(name, fontsize=9)
        axes[1, col].imshow(mask, cmap="gray")
        for ax in (axes[0, col], axes[1, col]):
            ax.axis("off")
    axes[0, 0].set_ylabel("brute")
    axes[1, 0].set_ylabel("masque")
    fig.suptitle("Pretraitement : seuil 128, polarite auto, recadrage")
    fig.tight_layout()
    fig.savefig(PLOTS / "preprocessing.png", dpi=150)
    plt.close(fig)


def fig_skeletons():
    """Superposition du squelette (Zhang-Suen) sur le masque pour 5 exemples."""
    fig, axes = plt.subplots(2, len(EXAMPLES), figsize=(13, 5))
    for col, name in enumerate(EXAMPLES):
        mask = load_mask(DATASET / name)
        axes[0, col].imshow(mask, cmap="gray")
        axes[0, col].set_title(name, fontsize=9)
        skel = skeletonize(mask)
        # Masque assombri en arrière-plan, squelette en couleur par-dessus
        axes[1, col].imshow(mask // 4, cmap="gray")
        axes[1, col].imshow(np.ma.masked_where(~skel, skel), cmap="autumn")
        for ax in (axes[0, col], axes[1, col]):
            ax.axis("off")
    axes[0, 0].set_ylabel("masque")
    axes[1, 0].set_ylabel("squelette")
    fig.suptitle("Silhouettes et squelettes (Zhang-Suen)")
    fig.tight_layout()
    fig.savefig(PLOTS / "skeletons.png", dpi=150)
    plt.close(fig)


def fig_evaluation():
    """Courbes P/R/F1 en fonction de K, et mAP, pour chaque combinaison rep x métrique."""
    import csv
    rows = list(csv.DictReader((ROOT / "results" / "evaluation.csv").open()))
    ks = sorted({int(r["k"]) for r in rows})
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    cols = ("precision", "recall", "f1", "map")
    for ax, col in zip(axes, cols):
        for metric in METRICS:
            for rep in REPS:
                sel = [r for r in rows if r["metric"] == metric and r["rep"] == rep]
                if col == "map":
                    ax.scatter([f"{rep}/{metric[:3]}"], [float(sel[0][col])], label=f"{rep} {metric[:3]}")
                else:
                    ax.plot(ks, [float(r[col]) for r in sorted(sel, key=lambda r: int(r["k"]))],
                            marker="o", label=f"{rep} {metric[:3]}")
        ax.set_title(col)
        ax.set_ylim(0, 1)
    axes[0].legend(fontsize=7)
    fig.suptitle("Comparaison A / B / C selon la distance et le cutoff K")
    fig.tight_layout()
    fig.savefig(PLOTS / "evaluation.png", dpi=150)
    plt.close(fig)


def fig_retrieval_examples():
    """Pour 3 requêtes, affiche les 5 plus proches voisins avec les vecteurs A et C."""
    with np.load(ARCHIVE) as z:
        names = z["names"].tolist()
        vecs = {r: z[r] for r in REPS}
    for query in EXAMPLES[:3]:
        i = names.index(query)
        fig, axes = plt.subplots(2, 6, figsize=(13, 4.5))
        # Deux lignes : résultats avec le vecteur A, puis avec la fusion C
        for row, rep in enumerate(("A", "C")):
            scores = distance(vecs[rep][i], vecs[rep], "manhattan")
            order = sorted((j for j in range(len(names)) if j != i),
                           key=lambda j: (scores[j], names[j]))[:5]
            cells = [query] + [names[j] for j in order]
            for col, name in enumerate(cells):
                ax = axes[row, col]
                ax.imshow(Image.open(DATASET / name).convert("L"), cmap="gray")
                ax.set_xticks([]); ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel(f"vecteur {rep}")
                    ax.set_title("requete", fontsize=8)
                else:
                    # Titre en vert si même catégorie, rouge sinon
                    ok = category(name) == category(query)
                    ax.set_title(name, fontsize=7, color="green" if ok else "red")
        fig.suptitle(f"Requete {query} — 5 plus proches (Manhattan), vert = meme categorie")
        fig.tight_layout()
        fig.savefig(PLOTS / f"retrieval_{Path(query).stem}.png", dpi=150)
        plt.close(fig)


def fig_category_map():
    """Barres de mAP par représentation et distance (K=5)."""
    import csv
    from collections import defaultdict
    rows = list(csv.DictReader((ROOT / "results" / "evaluation.csv").open()))
    # mAP global par combinaison rep x métrique (le mAP ne dépend pas de K)
    labels, vals = [], []
    for r in rows:
        if r["k"] == "5":
            labels.append(f"{r['rep']}\n{r['metric'][:3]}")
            vals.append(float(r["map"]))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, vals, color=["#4C72B0", "#55A868", "#C44E52"] * 2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mAP")
    ax.set_title("mAP par representation et distance (K=5, identical au mAP global)")
    fig.tight_layout()
    fig.savefig(PLOTS / "map_bars.png", dpi=150)
    plt.close(fig)


def main():
    """Génère toutes les figures du rapport dans results/plots/."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig_dataset()
    fig_preprocessing()
    fig_skeletons()
    fig_evaluation()
    fig_retrieval_examples()
    fig_category_map()
    print("plots written to", PLOTS)


if __name__ == "__main__":
    main()
