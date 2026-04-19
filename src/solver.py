import cv2
import numpy as np


def is_valid(grid, row, col, num):
    if num in grid[row, :]: return False
    if num in grid[:, col]: return False
    br, bc = (row // 3) * 3, (col // 3) * 3
    if num in grid[br:br+3, bc:bc+3]: return False
    return True


def solve(grid):
    # Résout le sudoku in-place par backtracking. Retourne True si résolu.
    for row in range(9):
        for col in range(9):
            if grid[row, col] == 0:
                for num in range(1, 10):
                    if is_valid(grid, row, col, num):
                        grid[row, col] = num
                        if solve(grid):
                            return True
                        grid[row, col] = 0
                return False
    return True


def validate_grid(matrix):
    # Vérifie l'absence de doublons. Retourne (True, 'ok') ou (False, message).
    for i in range(9):
        row = matrix[i][matrix[i] > 0]
        if len(row) != len(set(row)):
            return False, f"doublon ligne {i}"
        col = matrix[:, i][matrix[:, i] > 0]
        if len(col) != len(set(col)):
            return False, f"doublon colonne {i}"
    for br in range(3):
        for bc in range(3):
            box = matrix[br*3:(br+1)*3, bc*3:(bc+1)*3].flatten()
            box = box[box > 0]
            if len(box) != len(set(box)):
                return False, f"doublon box ({br},{bc})"
    return True, "ok"


def print_grid(matrix, label=""):
    if label:
        print(f"\n{label}")
    print("+-------"*3 + "+")
    for r in range(9):
        s = "│"
        for c in range(9):
            v = matrix[r, c]
            s += f" {v if v else '.'}"
            if c in (2, 5): s += " │"
        s += " │"
        print(s)
        if r in (2, 5): print("+-------"*3 + "+")
    print("+-------"*3 + "+")


def visualize_solution(grid_img, original, solved):
    # Superpose les chiffres du solveur (vert) sur l'image de la grille pour vérification visuelle.
    img = cv2.imread(grid_img) if isinstance(grid_img, str) else grid_img.copy()
    if img is None:
        img = np.ones((495, 495, 3), dtype=np.uint8) * 240
    h, w = img.shape[:2]
    for row in range(9):
        for col in range(9):
            if original[row, col] == 0 and solved[row, col] != 0:
                y1 = int(row * h / 9); y2 = int((row + 1) * h / 9)
                x1 = int(col * w / 9); x2 = int((col + 1) * w / 9)
                cx = (x1 + x2) // 2;   cy = (y1 + y2) // 2
                cv2.putText(img, str(solved[row, col]), (cx - 8, cy + 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 0), 2)
    for i in range(10):
        thick = 3 if i % 3 == 0 else 1
        y = int(i * h / 9); x = int(i * w / 9)
        cv2.line(img, (0, y), (w, y), (0, 0, 0), thick)
        cv2.line(img, (x, 0), (x, h), (0, 0, 0), thick)
    return img
