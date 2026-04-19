"""
4 : Extraction des chiffres par template matching (IoU + trous).
"""

import cv2
import numpy as np
import time

from src.browser import start_driver, screenshot_to_cv2, accept_cookies
from src.yolo import load_model, detect_grid, WEIGHTS
from src.matching import load_templates, extract_grid, visualize_grid


def main():
    templates = load_templates()
    if not templates:
        print("Aucun template, lancer -> step4a_create_templates.py")
        return

    model = load_model()

    driver = start_driver()
    try:
        driver.get("https://sudoku.com")
        accept_cookies(driver)
        time.sleep(2.5)
        img_bgr = screenshot_to_cv2(driver)
    finally:
        driver.quit()

    grid_img, _, conf = detect_grid(model, img_bgr)
    if grid_img is None:
        print("Aucune grille détectée.")
        return
    print(f"conf={conf:.3f}")

    cv2.imwrite("grid_extracted.png", grid_img)
    print("grid_extracted.png sauvegardé")

    matrix = extract_grid(grid_img, templates)

    print("\nGrille détectée:")
    print(matrix)
    np.savetxt("sudoku_grid.txt", matrix, fmt='%d')
    print("sudoku_grid.txt sauvegardé")

    vis = visualize_grid(grid_img, matrix)
    cv2.imwrite("grid_with_detection.png", vis)
    print("grid_with_detection.png sauvegardé")

    filled = int(np.sum(matrix > 0))
    print(f"\n[stats] {filled}/81 cases remplies, {81-filled}/81 vides")


if __name__ == "__main__":
    main()
