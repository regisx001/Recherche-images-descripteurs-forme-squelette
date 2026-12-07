# Recherche d'images par descripteurs de forme et de squelette

Système de recherche d'images par le contenu sur 180 silhouettes binaires,
sans apprentissage profond : descripteurs géométriques de forme/contour,
statistiques de squelette, et leur fusion.

## Démarrage rapide

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from src.features import build; build()"
.venv/bin/python -m src.search apple-1.jpg --rep C --metric manhattan -k 5
.venv/bin/python -m src.evaluate
.venv/bin/python -m unittest discover -s tests
```

## Contenu

- [docs/usage.md](docs/usage.md) — commandes détaillées
- [docs/architecture.md](docs/architecture.md) — structure du projet
- [report/report.md](report/report.md) — rapport académique (résultats: mAP 0.7990, fusion + Manhattan)
- [legacy/](legacy/) — ancienne version archivée
- `results/` — index (`features.npz`) et évaluation (`evaluation.csv`)
