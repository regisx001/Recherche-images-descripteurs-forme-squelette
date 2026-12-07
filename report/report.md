# Système de recherche d'images basé sur les descripteurs de forme et de squelette

**Rapport académique** — devoir individuel, M'hamed AIT KBIR.

## Résumé

Sur un corpus de 180 silhouettes binaires réparties en 10 catégories (d'après le
préfixe des fichiers), nous comparons trois représentations pour la recherche
d'images par le contenu : descripteurs de forme/contour (A, 10 dimensions),
statistiques de squelette (B, 4 dimensions) et leur concaténation (C, 14
dimensions). La pertinence est définie par le préfixe de fichier. La fusion C
avec la distance de Manhattan obtient la meilleure mAP (**0.7990**) et la
meilleure précision à 5 (**0.8860**). Le squelette seul reste en retrait
(mAP 0.5496), ce qui indique que la géométrie du contour domine pour ce corpus.

## 1. Introduction

La recherche d'images par le contenu vise à retrouver, à partir d'une image requête, les images les plus
similaires d'une base. Ce travail se restreint aux descripteurs géométriques
explicites — aucun réseau de neurones ni descripteur appris — afin de rendre
chaque choix interprétable.

## 2. Jeu de données

- 180 images JPEG binaires (`dataset/Formes/`), niveaux de gris stricts 0/255.
- 10 catégories déduites du préfixe : apple, bat, bell, bird, camel (19),
  car (1, singleton exclu des moyennes), carriage, children, chopper, classic (20 chacune).

## 3. Prétraitement

Seuil à 128, polarité du fond déduite de la bordure de l'image, puis recadrage
sur le premier plan avec une marge de 8 px. Aucun redimensionnement ni
rotation : la géométrie des formes ne doit pas être déformée, puisque tous les
descripteurs en dépendent.

## 4. Descripteurs

**Forme/contour (vecteur A, 10 valeurs)** : rapport aire/boîte englobante,
périmètre normalisé `P/√S`, circularité `4πS/P²`, et les 7 moments de Hu
(compressés par un log signé avant standardisation).

**Squelette (vecteur B, 4 valeurs)** : après amincissement de Zhang–Suen, le
squelette est vu comme un graphe de pixels pondéré ; on en extrait la longueur
totale, le nombre de points terminaux, le nombre de jonctions (pixels adjacents
groupés pour ne compter qu'un nœud) et la longueur moyenne des branches.

**Fusion (vecteur C)** : concaténation de A et B, chaque bloc étant
standardisé (z-score) sur l'ensemble du corpus.

## 5. Recherche et évaluation

Distances : euclidienne et Manhattan. Métriques : Precision@K, Recall@K,
F1@K (K = 5, 10, 15) et mAP sur le classement complet, en excluant la requête
de ses propres résultats. 179 requêtes exploitables (le singleton `car` est
retiré des moyennes).

## 6. Résultats

| Métrique | Rep. | K | P | R | F1 | mAP |
|---|---|---|---|---|---|---|
| manhattan | C | 5 | **0.8860** | 0.2345 | 0.3708 | **0.7990** |
| manhattan | A | 5 | 0.8626 | 0.2282 | 0.3609 | 0.7732 |
| manhattan | B | 5 | 0.6726 | 0.1779 | 0.2814 | 0.5496 |
| euclidean | C | 5 | 0.8503 | 0.2250 | 0.3559 | 0.7552 |
| euclidean | A | 5 | 0.8436 | 0.2233 | 0.3530 | 0.7370 |
| euclidean | B | 5 | 0.6693 | 0.1770 | 0.2800 | 0.5372 |

Les tendances sont identiques à K=10 et K=15 (voir `results/evaluation.csv`).

## 7. Discussion

- La concaténation améliore systématiquement la forme seule, mais le gain vient
  presque entièrement du bloc A : le squelette, seul, est nettement moins
  discriminant sur ce corpus.
- Circularité et périmètre normalisé sont liés algébriquement
  (`C = 4π/Pn²`) ; une étude d'ablation pourrait retirer l'une des deux.
- La pertinence par préfixe est une approximation reproductible mais rigide :
  elle ne juge pas la ressemblance entre catégories voisines.
- La standardisation est estimée sur les 180 images, requêtes comprises ; les
  résultats ne décrivent donc que ce corpus.

## 8. Conclusion

Un système léger, interprétable et reproductible atteint mAP = 0.7990 sur ce
corpus avec la fusion forme + squelette et la distance de Manhattan. Les
travaux futurs porteraient sur l'ablation des descripteurs redondants et sur
une vérité terrain visuelle indépendante.

## Reproduction

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.features        # construit results/features.npz
.venv/bin/python -m src.search apple-1.jpg --rep C --metric manhattan -k 5
.venv/bin/python -m src.evaluate        # écrit results/evaluation.csv
.venv/bin/python -m unittest discover -s tests
```
