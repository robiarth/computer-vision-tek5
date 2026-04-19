"""
2b : Fine-tuning YOLOv8n pour la detection de la grille sudoku.
"""

import os
from ultralytics import YOLO

DATA_YAML = os.path.abspath("dataset/data.yaml")
MODEL_BASE = "yolov8n.pt"
EPOCHS = 60
IMG_SIZE = 640
BATCH = 8
PROJECT = "runs/detect"
RUN_NAME = "sudoku_grid"


def main():
    print(f"[train] Chargement de {MODEL_BASE}")
    model = YOLO(MODEL_BASE)

    print(f"[train] Démarrage — {EPOCHS} epochs, imgsz={IMG_SIZE}")
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        project=PROJECT,
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )

    best = os.path.join(PROJECT, RUN_NAME, "weights", "best.pt")
    print(f"\n[done] Poids sauvegardés → {best}")

    print("\n[eval] Évaluation sur le val set...")
    metrics = model.val()
    print(f"[eval] mAP50     : {metrics.box.map50:.4f}")
    print(f"[eval] mAP50-95  : {metrics.box.map:.4f}")
    print(f"[eval] Précision : {metrics.box.mp:.4f}")
    print(f"[eval] Rappel    : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
