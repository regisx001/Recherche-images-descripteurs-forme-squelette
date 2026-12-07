# Recherche d'images par le contenu — Descripteurs de forme et de squelette

**Rapport académique** — Devoir individuel, M'hamed AIT KBIR

---

## Résumé

Sur un corpus de 180 silhouettes binaires réparties en dix catégories, ce rapport évalue trois représentations pour la recherche d'images par le contenu (CBIR) géométrique : les descripteurs de forme et de contour (vecteur **A**, 10 dimensions), les statistiques de squelette (vecteur **B**, 4 dimensions) et leur concaténation standardisée (vecteur **C**, 14 dimensions). La pertinence est définie par le préfixe des fichiers ; 179 requêtes possèdent au moins un voisin pertinent. Avec la distance de Manhattan, la fusion atteint une **précision à 5 de 0,8860** et une **mAP de 0,7990**, contre 0,7732 pour la forme seule et 0,5496 pour le squelette seul. Le système, léger et interprétable, est entièrement reproductible.

---

## 1. Introduction

### 1.1 Contexte
La recherche d'images par le contenu (Content-Based Image Retrieval, CBIR) vise à retrouver, à partir d'une image requête, les images les plus similaires dans une base documentaire, sans recourir à des annotations textuelles manuelles. Les systèmes modernes s'appuient massivement sur des réseaux de neurones profonds ; cette approche, bien que performante, produit des représentations difficilement interprétables.

### 1.2 Objectif
Ce devoir se restreint délibérément aux **descripteurs géométriques explicites** de la forme et de son squelette. Aucun réseau de neurones, descripteur appris ou embedding visuel n'est utilisé : chaque composante du système doit être interprétable et justifiable mathématiquement.

### 1.3 Problématique
Quelles représentations géométriques permettent de discriminer au mieux dix catégories de silhouettes binaires, et l'information topologique véhiculée par le squelette apporte-t-elle un gain réel et mesurable par rapport aux seuls descripteurs de forme et de contour ?

### 1.4 Contributions
- Un pipeline complet et reproductible : prétraitement → extraction → indexation → recherche → évaluation
- Trois vecteurs de caractéristiques (forme, squelette, fusion) comparés selon un protocole identique
- Une évaluation quantitative (P@K, R@K, F1@K, mAP) et qualitative (planches de requêtes)

---

## 2. Jeu de données

Le corpus `Formes/` contient **180 images JPEG binaires** (niveaux de gris stricts 0/255) réparties en dix catégories :

| Catégorie | Images | Préfixe |
|---|---|---|
| Pomme | 20 | `apple` |
| Chauve-souris | 20 | `bat` |
| Cloche | 20 | `bell` |
| Oiseau | 20 | `bird` |
| Chameau | 19 | `camel` |
| Voiture | 1 | `car` |
| Carrosse | 20 | `carriage` |
| Enfants | 20 | `children` |
| Hélicoptère | 20 | `chopper` |
| Voiture classique | 20 | `classic` |

La catégorie est déduite du préfixe du nom de fichier. Faute d'annotations fournies, la **vérité terrain** est définie par ce préfixe : deux images sont pertinentes l'une pour l'autre si elles partagent la même catégorie. Cette règle est reproductible et objective, bien que rigide (voir §8).

---

## 3. Prétraitement

Trois opérations sont appliquées à chaque image :

1. **Seuillage à 128** après conversion en niveaux de gris (suffisant car les images sont strictement binaires)
2. **Détection automatique de la polarité du fond** par majorité des pixels de bordure, avec inversion pour obtenir une forme blanche sur fond noir
3. **Recadrage sur le premier plan** avec une marge de 8 pixels

**Justification** : aucun redimensionnement ni rotation n'est appliqué, car tous les descripteurs dépendent de la géométrie des formes. Le recadrage élimine les translations parasites sans altérer la forme.

---

## 4. Descripteurs de caractéristiques

### 4.1 Vecteur A — Forme et contour (10 dimensions)
Soit $S$ l'aire, $P$ le périmètre et $B$ l'aire de la boîte englobante :

1. Rapport d'aire $S/B$
2. Périmètre normalisé $P/\sqrt{S}$
3. Circularité $C = 4\pi S/P^2$
4. Les 7 moments invariants de Hu, compressés par $\mathrm{sign}(h)\log_{10}(1+|h|/10^{-16})$

### 4.2 Vecteur B — Squelette (4 dimensions)
Après amincissement de Zhang–Suen, le squelette est modélisé comme un graphe de pixels pondéré :

1. Longueur totale du squelette
2. Nombre de points terminaux (degré 1)
3. Nombre de jonctions (degré ≥ 3, regroupées spatialement)
4. Longueur moyenne des branches (chemins entre nœuds)

### 4.3 Vecteur C — Fusion (14 dimensions)
Concaténation de A et B, chaque bloc standardisé indépendamment (z-score sur les 180 images). Les paramètres de standardisation sont sauvegardés avec l'index pour projeter toute requête externe de la même manière.

---

## 5. Moteur de recherche

Pour une requête $q$ et une représentation $r \in \{A,B,C\}$, le système calcule la distance entre le vecteur de $q$ et chaque vecteur indexé, puis retourne les $k$ plus proches voisins (requête exclue de ses propres résultats).

**Distances étudiées** : euclidienne $\|q-x\|_2$ et Manhattan $\|q-x\|_1$. Cette dernière est moins sensible aux valeurs aberrantes.

```bash
python -m src.search apple-1.jpg --rep C --metric manhattan -k 5
```

---

## 6. Protocole d'évaluation

**Métriques** (pour $K \in \{5,10,15\}$) :
- P@K = hits@K / K
- R@K = hits@K / total pertinents
- F1@K = 2·hits@K / (K + total pertinents)
- **mAP** : moyenne des précisions moyennes sur le classement complet (métrique principale)

**Protocole** : recherche exhaustive (leave-one-out), 179 requêtes exploitables (le singleton `car` est exclu). Résultats détaillés dans `results/evaluation.csv`.

---

## 7. Résultats

### P@5, R@5, F1@5 (179 requêtes)

| Distance | Vecteur | P@5 | R@5 | F1@5 |
|---|---|---|---|---|
| Manhattan | **C (fusion)** | **0,8860** | **0,2345** | **0,3708** |
| Manhattan | A (forme) | 0,8626 | 0,2282 | 0,3609 |
| Manhattan | B (squelette) | 0,6726 | 0,1779 | 0,2814 |
| Euclidienne | C (fusion) | 0,8503 | 0,2250 | 0,3559 |
| Euclidienne | A (forme) | 0,8436 | 0,2233 | 0,3530 |
| Euclidienne | B (squelette) | 0,6693 | 0,1770 | 0,2800 |

### mAP par configuration

| Distance | Vecteur | mAP |
|---|---|---|
| Manhattan | **C (fusion)** | **0,7990** |
| Manhattan | A (forme) | 0,7732 |
| Manhattan | B (squelette) | 0,5496 |
| Euclidienne | C (fusion) | 0,7552 |
| Euclidienne | A (forme) | 0,7370 |
| Euclidienne | B (squelette) | 0,5372 |

**Observations** : la fusion C domine systématiquement ; Manhattan surpasse l'euclidienne d'environ 3 points de mAP pour chaque représentation ; le contour (A) surpasse largement le squelette seul (B).

---

## 8. Discussion et limites

- **Apport du squelette** : gain réel mais marginal (+2,6 pts de mAP). Quatre scalaires ne capturent pas la disposition spatiale des branches.
- **Redondance** : circularité et périmètre normalisé sont liés ($C = 4\pi/P_n^2$) ; une ablation serait pertinente.
- **Vérité terrain rigide** : le préfixe ne juge pas les ressemblances inter-catégories.
- **Standardisation sur le corpus entier** : les résultats ne décrivent que ce corpus.

---

## 9. Conclusion

Un système CBIR léger, interprétable et reproductible atteint une **mAP de 0,7990** avec la fusion forme + squelette et la distance de Manhattan. Les descripteurs de contour dominent ; le squelette apporte un gain marginal mais réel. Perspectives : enrichir le vecteur de squelette, ablation des descripteurs redondants, vérité terrain visuelle indépendante.

---

## Reproduction

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from src.features import build; build()"
.venv/bin/python -m src.search apple-1.jpg --rep C --metric manhattan -k 5
.venv/bin/python -m src.evaluate
.venv/bin/python -m unittest discover -s tests
```
