"""
6 : Test du template matching sur X grilles successives.
"""

import cv2
import numpy as np
import time

from src.browser import start_driver, screenshot_to_cv2, accept_cookies, new_grid
from src.yolo import load_model, detect_grid, WEIGHTS
from src.matching import load_templates, extract_grid, visualize_grid
from src.solver import print_grid

NB_GRILLES = 3


def main():
    templates = load_templates()
    if not templates:
        print("[Aucun template. Lancer step4a_create_templates.py")
        return
    print(f"{len(templates)} templates chargés")

    model = load_model()
    driver = start_driver()
    results_list = []
    try:
        driver.get("https://sudoku.com")
        accept_cookies(driver)
        time.sleep(2.5)

        for i in range(1, NB_GRILLES + 1):
            print(f"[grille {i}/{NB_GRILLES}] Capture...")
            img_bgr = screenshot_to_cv2(driver)
            grid_img, _, conf = detect_grid(model, img_bgr)
            if grid_img is None:
                print("Grille non détectée")
                new_grid(driver)
                continue
            print(f"YOLO conf={conf:.3f}, taille={grid_img.shape[1]}x{grid_img.shape[0]}")
            matrix = extract_grid(grid_img, templates)
            print_grid(matrix, f"Grille {i}:")
            vis = visualize_grid(grid_img, matrix)
            cv2.imwrite(f"grid_test_{i}.png", vis)
            print(f"grid_test_{i}.png sauvegardé")
            results_list.append((i, matrix))
            if i < NB_GRILLES:
                new_grid(driver)
    finally:
        driver.quit()

    print(f"RESUME:{len(results_list)} grilles")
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
