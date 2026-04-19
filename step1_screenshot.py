"""
1 : Ouvrir sudoku.com et capturer un screenshot quand la grille est chargée.
"""

import time
import numpy as np
import cv2

from src.browser import start_driver, screenshot_to_cv2, accept_cookies

SUDOKU_URL = "https://sudoku.com"
SCREENSHOT_PATH = "sudoku_grid.png"
GRID_CHECK_INTERVAL = 0.5
GRID_TIMEOUT = 30


def grid_is_loaded(driver):
    img_bgr = screenshot_to_cv2(driver)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=100, minLineLength=80, maxLineGap=5)
    if lines is None:
        return False
    straight_lines = 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 5 or angle > 175 or (85 < angle < 95):
            straight_lines += 1
    return straight_lines >= 18


def main():
    driver = start_driver()
    try:
        driver.get(SUDOKU_URL)
        accept_cookies(driver)

        print("chargement de la grille")
        deadline = time.time() + GRID_TIMEOUT
        loaded = False
        while time.time() < deadline:
            if grid_is_loaded(driver):
                loaded = True
                print("Grille détectée")
                break
            time.sleep(GRID_CHECK_INTERVAL)

        if not loaded:
            print("Timeout — screenshot quand même.")

        img_bgr = screenshot_to_cv2(driver)
        cv2.imwrite(SCREENSHOT_PATH, img_bgr)
        print(f"Screenshot save -> {SCREENSHOT_PATH}")
    finally:
        driver.quit()
        print("Navigateur fermé")


if __name__ == "__main__":
    main()
