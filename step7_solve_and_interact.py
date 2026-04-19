"""
7 : Pipeline complet : screenshot -> YOLO -> extraction -> resolution -> saisie.
"""

import cv2
import numpy as np
import time

from selenium.webdriver.common.by import By

from src.browser import start_driver, screenshot_to_cv2, accept_cookies
from src.yolo import load_model, detect_grid, WEIGHTS
from src.matching import load_templates, extract_grid
from src.solver import validate_grid, solve, print_grid

INPUT_DELAY = 0.08


def cell_viewport_center(row, col, bbox_crop):
    x1, y1, x2, y2 = bbox_crop
    cx = int(x1 + (col + 0.5) * (x2 - x1) / 9)
    cy = int(y1 + (row + 0.5) * (y2 - y1) / 9)
    return cx, cy


def click_cell(driver, cx, cy):
    driver.execute_script("""
        var el = document.elementFromPoint(arguments[0], arguments[1]);
        if (el) {
            el.dispatchEvent(new MouseEvent('mousedown', {bubbles:true, clientX:arguments[0], clientY:arguments[1]}));
            el.dispatchEvent(new MouseEvent('mouseup', {bubbles:true, clientX:arguments[0], clientY:arguments[1]}));
            el.dispatchEvent(new MouseEvent('click', {bubbles:true, clientX:arguments[0], clientY:arguments[1]}));
        }
    """, cx, cy)


def enter_solution(driver, original, solved, bbox_crop):
    body = driver.find_element(By.TAG_NAME, 'body')
    count = 0
    for row in range(9):
        for col in range(9):
            if original[row, col] != 0:
                continue
            digit = solved[row, col]
            if digit == 0:
                continue
            cx, cy = cell_viewport_center(row, col, bbox_crop)
            click_cell(driver, cx, cy)
            time.sleep(INPUT_DELAY)
            body.send_keys(str(digit))
            time.sleep(INPUT_DELAY)
            count += 1
    return count


def main():
    templates = load_templates()
    if not templates or len(templates) < 9:
        print("Templates incomplets. Lancer step4a_create_templates.py")
        return

    model = load_model()
    driver = start_driver()
    try:
        driver.get("https://sudoku.com")
        accept_cookies(driver)
        time.sleep(2.5)
        img_bgr = screenshot_to_cv2(driver)
        grid_img, bbox_crop, conf = detect_grid(model, img_bgr)
        if grid_img is None:
            print("Grille non détectée.")
            return
        print(f"conf={conf:.3f}  bbox={bbox_crop}")
        cv2.imwrite("grid_extracted.png", grid_img)

        print("[extraction] Lecture des chiffres...")
        original = extract_grid(grid_img, templates)
        print_grid(original, "Grille initiale:")
        print(f"  {int(np.sum(original > 0))}/81 chiffres reconnus")

        valid, msg = validate_grid(original)
        if not valid:
            print(f"Grille invalide : {msg}")
            return

        solved = original.copy()
        if not solve(solved):
            print("Pas de solution trouvée.")
            return
        print_grid(solved, "Solution:")

        h, w = grid_img.shape[:2]
        vis = grid_img.copy()
        for r in range(9):
            for c in range(9):
                if original[r, c] == 0:
                    y1 = int(r*h/9); y2 = int((r+1)*h/9)
                    x1 = int(c*w/9); x2 = int((c+1)*w/9)
                    cv2.putText(vis, str(solved[r, c]), ((x1+x2)//2 - 8, (y1+y2)//2 + 9),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 160, 0), 2)
        cv2.imwrite("sudoku_solved.png", vis)
        print("sudoku_solved.png sauvegardé")

        nb = enter_solution(driver, original, solved, bbox_crop)

        time.sleep(3)
        cv2.imwrite("sudoku_completed.png", screenshot_to_cv2(driver))
        print("sudoku_completed.png sauvegardé")
        print("\nPipeline complet terminé")
        time.sleep(5)

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
