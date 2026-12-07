# Utilisation

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Construire l'index (une fois) :

```bash
.venv/bin/python -c "from src.features import build; build()"
```

Rechercher (la requête peut être un nom du dataset ou un chemin externe) :

```bash
.venv/bin/python -m src.search apple-1.jpg --rep C --metric manhattan -k 5
.venv/bin/python -m src.search bird-3.jpg --rep A --metric euclidean -k 10
```

- `--rep A` : forme/contour · `--rep B` : squelette · `--rep C` : fusion
- `--metric euclidean|manhattan`

Évaluer toutes les représentations :

```bash
.venv/bin/python -m src.evaluate     # résultats dans results/evaluation.csv
```

Tests :

```bash
.venv/bin/python -m unittest discover -s tests -v
```
