"""
2a : Collecte du dataset + auto-annotation pour YOLOv8.
"""

import os
import time
import random
import yaml
import numpy as np
import cv2

from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException

from src.browser import start_driver, screenshot_to_cv2, accept_cookies, new_grid

SUDOKU_URL = "https://sudoku.com"
SCREENSHOTS_PER_DIFF = 15
DIFFICULTIES = ["easy", "medium", "hard", "expert"]
DATASET_DIR = "dataset"
TRAIN_RATIO = 0.8
MIN_GRID_AREA_RATIO = 0.05


def click_difficulty(driver, difficulty):
    try:
        xpath = f"//a[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), '{difficulty}')]"
        btn = WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.XPATH, xpath)))
        btn.click()
        time.sleep(2.5)
    except (TimeoutException, NoSuchElementException):
        print(f" Difficulté '{difficulty}' non trouvée")


def detect_grid_bbox(img_bgr):
    # Détecte la bbox de la grille par contours (Canny + approxPolyDP).
    h_img, w_img = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 120)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = w_img * h_img * MIN_GRID_AREA_RATIO
    best = None
    best_score = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) < 4 or len(approx) > 8:
            continue
        x, y, w, h = cv2.boundingRect(approx)
        aspect = w / float(h)
        if not (0.75 < aspect < 1.25):
            continue
        if area > w_img * h_img * 0.80:
            continue
        if area > best_score:
            best_score = area
            best = (x, y, w, h)
    return best


def bbox_to_yolo(bbox, img_w, img_h):
    x, y, w, h = bbox
    return (x + w/2) / img_w, (y + h/2) / img_h, w / img_w, h / img_h


def build_dataset_dirs():
    for split in ("train", "val"):
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)


def write_data_yaml():
    data = {
        "path": os.path.abspath(DATASET_DIR),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["sudoku_grid"],
    }
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"[dataset] data.yaml → {yaml_path}")


def split_and_save(all_samples):
    random.shuffle(all_samples)
    n_train = int(len(all_samples) * TRAIN_RATIO)
    splits = {"train": all_samples[:n_train], "val": all_samples[n_train:]}
    for split, samples in splits.items():
        for idx, (img_bgr, bbox, _) in enumerate(samples):
            h_img, w_img = img_bgr.shape[:2]
            fname = f"{split}_{idx:04d}"
            cv2.imwrite(os.path.join(DATASET_DIR, "images", split, fname + ".jpg"), img_bgr)
            xc, yc, wn, hn = bbox_to_yolo(bbox, w_img, h_img)
            with open(os.path.join(DATASET_DIR, "labels", split, fname + ".txt"), "w") as f:
                f.write(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
    print(f"[dataset] {len(splits['train'])} train / {len(splits['val'])} val images sauvegardées.")


def save_preview(all_samples, n=8):
    chosen = random.sample(all_samples, min(n, len(all_samples)))
    thumb_size = (320, 200)
    thumbs = []
    for img_bgr, (x, y, w, h), diff in chosen:
        thumb = cv2.resize(img_bgr, thumb_size)
        fx = thumb_size[0] / img_bgr.shape[1]
        fy = thumb_size[1] / img_bgr.shape[0]
        cv2.rectangle(thumb, (int(x*fx), int(y*fy)), (int((x+w)*fx), int((y+h)*fy)), (0, 255, 0), 2)
        cv2.putText(thumb, diff, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
        thumbs.append(thumb)
    rows = []
    for i in range(0, len(thumbs), 4):
        row = thumbs[i:i+4]
        while len(row) < 4:
            row.append(np.zeros((thumb_size[1], thumb_size[0], 3), dtype=np.uint8))
        rows.append(np.hstack(row))
    cv2.imwrite("dataset_preview.png", np.vstack(rows))
    print("[preview] dataset_preview.png sauvegardé.")


def main():
    build_dataset_dirs()
    driver = start_driver()
    all_samples = []
    try:
        driver.get(SUDOKU_URL)
        accept_cookies(driver)
        time.sleep(2)
        for diff in DIFFICULTIES:
            print(f"\n[collect] Difficulté : {diff}")
            click_difficulty(driver, diff)
            for i in range(SCREENSHOTS_PER_DIFF):
                time.sleep(1.5)
                img = screenshot_to_cv2(driver)
                bbox = detect_grid_bbox(img)
                if bbox is not None:
                    all_samples.append((img.copy(), bbox, diff))
                    print(f"  [{i+1}/{SCREENSHOTS_PER_DIFF}] OK — bbox {bbox}")
                else:
                    print(f"  [{i+1}/{SCREENSHOTS_PER_DIFF}] SKIP — grille non détectée")
                if i < SCREENSHOTS_PER_DIFF - 1:
                    new_grid(driver)
    finally:
        driver.quit()
        print("\n[browser] Navigateur fermé.")

    print(f"\n[collect] Total images valides : {len(all_samples)}")
    if len(all_samples) < 10:
        print("[!] Pas assez d'images, vérifiez la détection de grille.")
        return
    split_and_save(all_samples)
    write_data_yaml()
    save_preview(all_samples)
    print("\n[done] Dataset prêt. Lancez step2b_train_yolo.py")


if __name__ == "__main__":
    main()
