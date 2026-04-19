# Sudoku Solver — Computer Vision

Résolution automatique de grilles sudoku sur sudoku.com à l'aide de la vision par ordinateur.
Le programme ouvre le site, détecte la grille, lit les chiffres, résout la grille et la remplit automatiquement.

---

## Prérequis

- Python 3.10 ou plus récent
- Google Chrome installé
- chromedriver compatible avec la version de Chrome (géré automatiquement par webdriver-manager)

Créer et activer l'environnement virtuel :

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install ultralytics easyocr
```

---

## Structure du projet

```
step1_screenshot.py         ouvre sudoku.com et capture l'écran
step2a_collect_data.py      détecte la grille (Canny) et construit le dataset YOLO
step2b_train_yolo.py        entraîne YOLOv8n pour détecter la grille
step2c_test_yolo.py         vérifie les détections du modèle entraîné
step3_visualize_dataset.py  affiche les images annotées du dataset
step4a_create_templates.py  crée les templates de chiffres (outil interactif)
step4_extract_digits.py     extraction par template matching
step4c_extract_digits_easyocr.py  extraction par EasyOCR
step5_solve_sudoku.py       résoudre une grille depuis un fichier texte
step6_test_3grids.py        tester les deux approches sur 3 grilles
step7_solve_and_interact.py pipeline complet

src/                        modules partagés
    browser.py              helpers Selenium
    yolo.py                 chargement du modèle et détection
    matching.py             template matching
    ocr.py                  extraction EasyOCR
    solver.py               solveur par backtracking

dataset/                    images et annotations YOLO
templates/                  images de référence pour les chiffres 1 à 9
runs/                       résultats d'entraînement YOLOv8
```

---

## Ordre d'exécution

### 1. Capturer un screenshot

```
python step1_screenshot.py
```

Ouvre Chrome, attend que la grille charge, enregistre `sudoku_grid.png`.

### 2. Construire le dataset et entraîner YOLO

```
python step2a_collect_data.py
python step2b_train_yolo.py
python step2c_test_yolo.py
```

Le modèle entraîné se trouve dans `runs/detect/sudoku_grid/weights/best.pt`.

> Note : en raison d'un paramètre PROJECT dans step2b, le chemin réel des poids est
> `runs/detect/runs/detect/sudoku_grid/weights/best.pt`. C'est ce chemin qui est
> utilisé dans `src/yolo.py`.

### 3. Créer les templates de chiffres

```
python step4a_create_templates.py
```

Outil interactif : cliquer sur chaque cellule contenant un chiffre pour enregistrer
les images de référence dans `templates/`.

### 4. Tester l'extraction

Template matching :
```
python step4_extract_digits.py
```

EasyOCR :
```
python step4c_extract_digits_easyocr.py
```

### 5. Tester le solveur seul

```
python step5_solve_sudoku.py
```

Lit `sudoku_grid.txt` et affiche la solution dans le terminal.

### 6. Tester sur 3 grilles

```
python step6_test_3grids.py
```

Compare les deux approches d'extraction sur les images `grid_test_1.png`,
`grid_test_2.png`, `grid_test_3.png`.

### 7. Pipeline complet

```
python step7_solve_and_interact.py
```

Enchaîne tout automatiquement : screenshot, détection YOLO, extraction des chiffres,
résolution, puis saisie dans le navigateur.

---

## API d'inférence

`api.py` expose un endpoint HTTP qui reçoit une image et retourne la grille 9x9 détectée.
Pas de Selenium, pas de navigateur — uniquement YOLO + extraction de chiffres.

### Lancer le serveur

```
pip install fastapi "uvicorn[standard]" python-multipart
uvicorn api:app --host 127.0.0.1 --port 8001
```

Le serveur charge le modèle YOLO et les templates au démarrage, puis attend les requêtes.

### Envoyer une image

Avec curl :
```
curl -X POST http://127.0.0.1:8001/extract -F "file=@sudoku_grid.png"
```

Avec Python :
```python
import requests

with open("sudoku_grid.png", "rb") as f:
    r = requests.post("http://127.0.0.1:8001/extract", files={"file": f})

print(r.json())
```

Réponse :
```json
{
  "grid": [
    [0, 6, 0, 3, 0, 8, 1, 0, 0],
    [6, 8, 1, 0, 0, 9, 6, 0, 0],
    ...
  ],
  "confidence": 0.9733
}
```

Le paramètre `method` permet de choisir l'approche d'extraction (défaut : `matching`) :
```
curl -X POST "http://127.0.0.1:8001/extract?method=easyocr" -F "file=@sudoku_grid.png"
```

La documentation interactive (Swagger) est disponible sur http://127.0.0.1:8001/docs.

### Docker

```
docker build -t sudoku-api .
docker run -p 8001:8000 sudoku-api
```

L'image copie `src/`, `templates/` et `runs/` — aucune dépendance Selenium ou Chrome.

---

## Format du fichier grille

`sudoku_grid.txt` contient 9 lignes de 9 chiffres séparés par des espaces.
Les cases vides sont représentées par 0.

Exemple :
```
5 3 0 0 7 0 0 0 0
6 0 0 1 9 5 0 0 0
0 9 8 0 0 0 0 6 0
8 0 0 0 6 0 0 0 3
4 0 0 8 0 3 0 0 1
7 0 0 0 2 0 0 0 6
0 6 0 0 0 0 2 8 0
0 0 0 4 1 9 0 0 5
0 0 0 0 8 0 0 7 9
```

---

## Dépendances principales

- opencv-python
- numpy
- selenium + webdriver-manager
- ultralytics (YOLOv8)
- easyocr
- Pillow
