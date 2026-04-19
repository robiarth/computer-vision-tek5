import cv2
import numpy as np
import easyocr


def init_reader():
    print("[easyocr] Chargement du modèle (quelques secondes)...")
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    print("[easyocr] Modèle prêt.")
    return reader


def extract_digit_easyocr(cell_img, reader):
    # Extrait le chiffre d'une case avec EasyOCR (CLAHE + upscale + padding).
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY) if len(cell_img.shape) == 3 else cell_img.copy()
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)
    scale = max(2, 80 // min(gray.shape[:2]))
    big = cv2.resize(gray, (gray.shape[1] * scale, gray.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
    PAD = 10
    padded = cv2.copyMakeBorder(big, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255)
    results = reader.readtext(
        padded, allowlist='123456789', detail=0, paragraph=False,
        min_size=5, text_threshold=0.25, low_text=0.15, width_ths=0.8,
    )
    if results:
        text = results[0].strip()
        if text and text[0].isdigit():
            return int(text[0])
    return 0


def extract_grid_easyocr(grid_img, reader):
    # Découpe la grille en 81 cases et extrait les chiffres avec EasyOCR.
    h, w = grid_img.shape[:2]
    sudoku = np.zeros((9, 9), dtype=int)
    for row in range(9):
        for col in range(9):
            y1 = int(row * h / 9);
            y2 = int((row + 1) * h / 9)
            x1 = int(col * w / 9);
            x2 = int((col + 1) * w / 9)
            mx = int((x2 - x1) * 0.12);
            my = int((y2 - y1) * 0.12)
            cell = grid_img[y1+my:y2-my, x1+mx:x2-mx]
            sudoku[row, col] = extract_digit_easyocr(cell, reader)
    return sudoku
