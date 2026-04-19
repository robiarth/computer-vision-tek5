"""
2c : Test du modele YOLOv8 fine-tune sur un screenshot en direct.
"""

import cv2
import time

from src.browser import start_driver, screenshot_to_cv2, accept_cookies
from src.yolo import load_model, detect_grid, WEIGHTS


def main():
    model = load_model()

    driver = start_driver()
    try:
        driver.get("https://sudoku.com")
        accept_cookies(driver)
        time.sleep(2.5)
        img_bgr = screenshot_to_cv2(driver)
    finally:
        driver.quit()

    grid_img, bbox_crop, conf = detect_grid(model, img_bgr)

    if grid_img is None:
        print("Aucune détection. Sauvegarde du screenshot brut.")
        cv2.imwrite("test_result.png", img_bgr)
        return

    x1, y1, x2, y2 = bbox_crop
    print(f"Grille détectée — bbox ({x1},{y1})→({x2},{y2})  conf={conf:.3f}")

    result_img = img_bgr.copy()
    cv2.rectangle(result_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(result_img, f"sudoku_grid {conf:.2f}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite("test_result.png", result_img)
    print("test_result.png sauvegardé")

    cv2.imwrite("test_crop.png", grid_img)
    print("test_crop.png sauvegardé")
    print(f"Résumé : Confiance : {conf:.3f}  |  Taille : {x2-x1}×{y2-y1} px")


if __name__ == "__main__":
    main()
