# Architecture

```
dataset/Formes/*.jpg     180 silhouettes binaires (10 catégories par préfixe)
src/preprocess.py        image -> masque binaire recadré (seuil 128, polarité auto)
src/descriptors.py       vecteur A (forme, 10) + vecteur B (squelette, 4)
src/features.py          construit et sauvegarde A/B/C standardisés (results/features.npz)
src/search.py            CLI de recherche: requête -> k plus proches voisins
src/evaluate.py          P@K / R@K / F1@K / mAP pour A/B/C x 2 distances
tests/test_search.py     tests unitaires
report/report.md         rapport académique
legacy/                  ancienne version du projet (archivée)
```

Flux : `preprocess -> descriptors -> features -> search -> evaluate`.
Les vecteurs sont standardisés une fois pour toutes et stockés dans
`results/features.npz` avec leurs moyennes/écarts-types, afin qu'une requête
externe soit projetée avec exactement la même transformation.
