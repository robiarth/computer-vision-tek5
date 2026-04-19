"""
4c : Extraction des chiffres avec EasyOCR (approche alternative).
"""

import cv2
import numpy as np
import time

from src.browser import start_driver, screenshot_to_cv2, accept_cookies, new_grid
from src.yolo import load_model, detect_grid, WEIGHTS
from src.ocr import init_reader, extract_grid_easyocr
from src.solver import print_grid

NB_GRILLES = 3


def visualize(grid_img, matrix):
    h, w = grid_img.shape[:2]
    vis = grid_img.copy()
    for row in range(9):
        for col in range(9):
            d = matrix[row, col]
            if d > 0:
                y1 = int(row*h/9); y2 = int((row+1)*h/9)
                x1 = int(col*w/9); x2 = int((col+1)*w/9)
                cv2.putText(vis, str(d), ((x1+x2)//2 - 9, (y1+y2)//2 + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
    for i in range(10):
        thick = 3 if i % 3 == 0 else 1
        cv2.line(vis, (int(i*w/9), 0), (int(i*w/9), h), (0, 0, 0), thick)
        cv2.line(vis, (0, int(i*h/9)), (w, int(i*h/9)), (0, 0, 0), thick)
    return vis


def main():
    reader = init_reader()
    print(f"Chargement de {WEIGHTS}...")
    model = load_model()

    driver = start_driver()
    results_list = []
    try:
        driver.get("https://sudoku.com")
        accept_cookies(driver)
        time.sleep(2.5)

        for i in range(1, NB_GRILLES + 1):
            print(f"\n{'='*50}")
            print(f"Grille {i}/{NB_GRILLES}")
            img_bgr = screenshot_to_cv2(driver)
            grid_img, _, conf = detect_grid(model, img_bgr)
            if grid_img is None:
                print("Grille non détectée")
                new_grid(driver)
                continue
            print(f"YOLO conf={conf:.3f}")
            matrix = extract_grid_easyocr(grid_img, reader)
            print_grid(matrix, f"Grille {i} (EasyOCR):")
            vis = visualize(grid_img, matrix)
            cv2.imwrite(f"grid_easyocr_{i}.png", vis)
            print(f"  [output] grid_easyocr_{i}.png sauvegardé")
            results_list.append((i, matrix))
            if i < NB_GRILLES:
                new_grid(driver)
    finally:
        driver.quit()

    print(f"RÉSUMÉ EasyOCR — {len(results_list)} grilles")
    for idx, mat in results_list:
        filled = int(np.sum(mat > 0))
        errors = []
        for r in range(9):
            row = mat[r][mat[r] > 0]
            if len(row) != len(set(row)):
                errors.append(f"ligne {r}")
        for c in range(9):
            col = mat[:, c][mat[:, c] > 0]
            if len(col) != len(set(col)):
                errors.append(f"col {c}")
        status = "OK" if not errors else f"DOUBLON ({', '.join(errors)})"
        print(f"  Grille {idx}: {filled}/81 — {status}")


if __name__ == "__main__":
    main()
