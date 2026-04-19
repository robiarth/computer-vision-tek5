# Comparaison des approches d'extraction de chiffres

Benchmark réalisé sur 10 grilles successives (sudoku.com, difficulté normale).
Les deux approches reçoivent le même crop YOLO en entrée — aucun accès réseau dans la mesure.

---

## Résultats

| Métrique                       | Template matching | EasyOCR   |
|-------------------------------|:-----------------:|:---------:|
| Temps moyen par grille        | 9 ms              | 3690 ms   |
| Chiffres détectés / 81 (moy.) | 38                | 38        |
| Taux de remplissage           | 46.9 %            | 46.9 %    |
| Grilles avec doublons         | 1 / 10            | 0 / 10    |
| Grilles sans doublon          | 9 / 10            | 10 / 10   |

---

## Détail par grille

| Grille | YOLO conf | match (ms) | fill | dup | ocr (ms) | fill | dup |
|:------:|:---------:|:----------:|:----:|:---:|:--------:|:----:|:---:|
| 1      | 0.976     | 6          | 38   | non | 3880     | 38   | non |
| 2      | 0.970     | 13         | 38   | non | 3636     | 38   | non |
| 3      | 0.972     | 9          | 38   | non | 3574     | 38   | non |
| 4      | 0.977     | 11         | 38   | non | 3665     | 38   | non |
| 5      | 0.974     | 8          | 38   | non | 3775     | 38   | non |
| 6      | 0.955     | 8          | 38   | **oui** | 3663 | 38 | non |
| 7      | 0.978     | 12         | 38   | non | 3658     | 38   | non |
| 8      | 0.978     | 7          | 38   | non | 3668     | 38   | non |
| 9      | 0.978     | 11         | 38   | non | 3661     | 38   | non |
| 10     | 0.981     | 7          | 38   | non | 3717     | 38   | non |

---

## Analyse

**Vitesse**

Le template matching est environ 410 fois plus rapide qu'EasyOCR (9 ms contre 3690 ms).
Cette différence s'explique par la nature des deux approches :
le matching compare pixel à pixel des images 28×28 normalisées (opération NumPy pure),
tandis qu'EasyOCR fait tourner deux réseaux de neurones (CRAFT pour la détection,
CRNN pour la reconnaissance) sur chacune des 81 cases.

**Précision**

Les deux approches détectent exactement le même nombre de chiffres sur toutes les grilles.
Le taux de remplissage de 46.9 % (38/81) correspond aux cases pré-remplies par le site —
les cases vides sont correctement identifiées comme telles par les deux méthodes.

**Fiabilité**

EasyOCR produit zéro doublon sur les 10 grilles.
Le template matching en produit un (grille 6, conf YOLO = 0.955, la plus basse du lot),
probablement dû à un léger recadrage de la grille qui a perturbé la normalisation d'un chiffre.

**Conclusion**

Pour ce cas d'usage (grilles sudoku.com avec une police fixe et un fond uniforme),
le template matching est un bon compromis : très rapide et fiable à 90 % sans GPU.
Cependant, si on cherche une fiabilité maximale, l'approche EasyOCR est meilleure, et son éxécution reste très rapide dans un contexte humain normal (environ 4 secondes)