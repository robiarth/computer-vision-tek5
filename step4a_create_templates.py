"""
4a : Creation interactive des templates de chiffres (1-9).
"""

import cv2
import numpy as np
import time
from pathlib import Path

from src.browser import start_driver, screenshot_to_cv2, accept_cookies
from src.yolo import load_model, detect_grid, WEIGHTS

TEMPLATES_DIR = Path("templates")

current_digit = 1
cells_data = []
grid_display = None
templates_created = {}


def preprocess_cell(cell_img):
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)


def extract_cells(grid_img):
    h, w = grid_img.shape[:2]
    cells = []
    for row in range(9):
        for col in range(9):
            y1 = int(row * h / 9); y2 = int((row + 1) * h / 9)
            x1 = int(col * w / 9); x2 = int((col + 1) * w / 9)
            mx = int((x2 - x1) * 0.15); my = int((y2 - y1) * 0.15)
            cells.append({
                'row': row, 'col': col,
                'coords': (x1, y1, x2, y2),
                'image': grid_img[y1+my:y2-my, x1+mx:x2-mx]
            })
    return cells


def mouse_callback(event, x, y, flags, param):
    global current_digit, cells_data, grid_display, templates_created
    if event != cv2.EVENT_LBUTTONDOWN or current_digit > 9:
        return
    h, w = grid_display.shape[:2]
    col = int(x * 9 / w)
    row = int(y * 9 / h)
    if not (0 <= row < 9 and 0 <= col < 9):
        return
    cell_info = cells_data[row * 9 + col]
    template = preprocess_cell(cell_info['image'])
    large_view = cv2.resize(template, (200, 200), interpolation=cv2.INTER_NEAREST)
    win = f"Chiffre {current_digit} ? (y=oui, n=non)"
    cv2.imshow(win, large_view)
    key = cv2.waitKey(0)
    cv2.destroyWindow(win)
    if key in (ord('y'), ord('Y')):
        path = TEMPLATES_DIR / f"digit_{current_digit}.png"
        cv2.imwrite(str(path), template)
        templates_created[current_digit] = path
        print(f"Template {current_digit} sauvegardé")
        x1, y1, x2, y2 = cell_info['coords']
        cv2.rectangle(grid_display, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(grid_display, str(current_digit), ((x1+x2)//2 - 15, (y1+y2)//2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imshow("Selection des chiffres (q pour quitter)", grid_display)
        current_digit += 1
        if current_digit > 9:
            print("\nTous les templates créés !")
        else:
            print(f"Cliquez sur une case avec le chiffre {current_digit}")


def main():
    global cells_data, grid_display, current_digit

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
        print(" Aucune grille détectée.")
        return

    TEMPLATES_DIR.mkdir(exist_ok=True)
    cells_data = extract_cells(grid_img)
    h, w = grid_img.shape[:2]
    grid_display = grid_img.copy()
    for i in range(10):
        thick = 3 if i % 3 == 0 else 1
        cv2.line(grid_display, (0, int(i*h/9)), (w, int(i*h/9)), (0, 255, 0), thick)
        cv2.line(grid_display, (int(i*w/9), 0), (int(i*w/9), h), (0, 255, 0), thick)

    print("\nInstructions:")
    print("  Cliquez sur une case contenant le chiffre indiqué")
    print("  'y' pour valider, 'n' pour réessayer, 'q' pour quitter")
    print(f"\nCliquez sur une case avec le chiffre {current_digit}")

    win = "Selection des chiffres (q pour quitter)"
    cv2.imshow(win, grid_display)
    cv2.setMouseCallback(win, mouse_callback)
    while True:
        key = cv2.waitKey(100)
        if key == ord('q') or current_digit > 9:
            break
    cv2.destroyAllWindows()
    print(f"\n{len(templates_created)} templates créés dans {TEMPLATES_DIR}/")


if __name__ == "__main__":
    main()
