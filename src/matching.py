import cv2
import numpy as np
from pathlib import Path

CELL_SIZE = 40 
NORM_SIZE = 28  # taille après normalisation au bounding box du digit
TEMPLATES_DIR = Path("templates")


def normalize_digit(binary_img):
    # Crop au bounding box du digit puis centre dans un canvas NORM_SIZE×NORM_SIZE -> comparaison invariante à l'échelle et à la position.
    coords = np.where(binary_img > 0)
    if len(coords[0]) == 0:
        return None
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    pad = 2
    h, w = binary_img.shape
    y1 = max(0, y_min - pad); y2 = min(h, y_max + pad + 1)
    x1 = max(0, x_min - pad); x2 = min(w, x_max + pad + 1)
    digit = binary_img[y1:y2, x1:x2]
    dh, dw = digit.shape
    aspect = dw / max(1, dh)
    if aspect > 1:
        new_w, new_h = NORM_SIZE, max(1, int(NORM_SIZE / aspect))
    else:
        new_h, new_w = NORM_SIZE, max(1, int(NORM_SIZE * aspect))
    resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
    _, resized = cv2.threshold(resized, 64, 255, cv2.THRESH_BINARY)
    canvas = np.zeros((NORM_SIZE, NORM_SIZE), dtype=np.uint8)
    yo = (NORM_SIZE - new_h) // 2
    xo = (NORM_SIZE - new_w) // 2
    canvas[yo:yo+new_h, xo:xo+new_w] = resized
    return canvas


def count_holes(norm_img):
    # Compte les trous fermés dans un digit binaire
    # Utilisé pour filtrer les candidats avant le calcul d'IoU -> regle le probleme 3/8 ou 5/6
    h, w = norm_img.shape
    inv = cv2.bitwise_not(norm_img)
    floodfilled = inv.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(floodfilled, mask, (0, 0), 128)
    holes_mask = (floodfilled == 255).astype(np.uint8) * 255
    n, _ = cv2.connectedComponents(holes_mask)
    return max(0, n - 1)


def load_templates(templates_dir=None):
    if templates_dir is None:
        templates_dir = TEMPLATES_DIR
    templates_dir = Path(templates_dir)
    templates = {}
    for digit in range(1, 10):
        path = templates_dir / f"digit_{digit}.png"
        if path.exists():
            t = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            t = np.squeeze(t)
            t_r = cv2.resize(t, (CELL_SIZE, CELL_SIZE), interpolation=cv2.INTER_AREA)
            _, t_bin = cv2.threshold(t_r, 127, 255, cv2.THRESH_BINARY)
            norm = normalize_digit(t_bin)
            if norm is not None:
                holes = count_holes(norm)
                templates[digit] = {"img": norm, "holes": holes}
                print(f"Template {digit} chargé, holes={holes}")
            else:
                print(f"Template {digit}")
        else:
            print(f"Template {digit} manquant")
    return templates if templates else None


def preprocess_cell(cell_img):
    # Convertit en niveaux de gris, redimensionne et binarise
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY) if len(cell_img.shape) == 3 else cell_img.copy()
    resized = cv2.resize(gray, (CELL_SIZE, CELL_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.adaptiveThreshold(resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 11, 2)


def extract_digit(cell_img, templates):
    if not templates:
        return 0
    proc = preprocess_cell(cell_img)
    norm = normalize_digit(proc)
    if norm is None:
        return 0
    cell_holes = count_holes(norm)
    cell_white = norm == 255
    best, best_iou = 0, 0.15
    for digit, tpl in templates.items():
        if abs(tpl["holes"] - cell_holes) > 1:
            continue
        inter = np.sum(cell_white & (tpl["img"] == 255))
        union = np.sum(cell_white | (tpl["img"] == 255))
        iou = inter / union if union > 0 else 0
        if iou > best_iou:
            best_iou = iou
            best = digit
    return best


def extract_grid(grid_img, templates):
    # Découpe la grille en 81 cases, extrait les chiffres avec extract_digit et retourne une matrice 9×9.
    h, w = grid_img.shape[:2]
    sudoku = np.zeros((9, 9), dtype=int)
    for row in range(9):
        for col in range(9):
            y1 = int(row * h / 9);
            y2 = int((row + 1) * h / 9)
            x1 = int(col * w / 9);
            x2 = int((col + 1) * w / 9)
            mx = int((x2 - x1) * 0.15);
            my = int((y2 - y1) * 0.15)
            cell = grid_img[y1+my:y2-my, x1+mx:x2-mx]
            sudoku[row, col] = extract_digit(cell, templates)
    return sudoku


def visualize_grid(grid_img, matrix, digit_color=(0, 200, 0)):
    # Superpose les chiffres reconnus sur l'image de la grille pour vérification visuelle.
    h, w = grid_img.shape[:2]
    vis = grid_img.copy()
    for row in range(9):
        for col in range(9):
            d = matrix[row, col]
            if d > 0:
                y1 = int(row * h / 9);
                y2 = int((row + 1) * h / 9)
                x1 = int(col * w / 9);
                x2 = int((col + 1) * w / 9)
                cx = (x1 + x2) // 2;
                cy = (y1 + y2) // 2
                cv2.putText(vis, str(d), (cx - 9, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, digit_color, 2)
    for i in range(10):
        thick = 3 if i % 3 == 0 else 1
        cv2.line(vis, (int(i*w/9), 0), (int(i*w/9), h), (200, 0, 0), thick)
        cv2.line(vis, (0, int(i*h/9)), (w, int(i*h/9)), (200, 0, 0), thick)
    return vis
