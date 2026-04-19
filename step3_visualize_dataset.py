"""
Étape 3 : Visualisation du dataset pour vérifier les annotations des grilles sudoku.

Enregistre 5 images avec leurs bounding boxes dans le dossier 'test'.
"""

import cv2
from pathlib import Path

DATASET_DIR = "dataset"
OUTPUT_DIR = "test"
NUM_IMAGES = 5

BBOX_COLOR = (0, 255, 0)  # Vert
BBOX_THICKNESS = 3
TEXT_COLOR = (0, 255, 0)
TEXT_THICKNESS = 2


def yolo_to_bbox(x_center, y_center, width, height, img_width, img_height):
    #Convertit les coordonnées YOLO en coordonnées pixel
    x_center_px = x_center * img_width
    y_center_px = y_center * img_height
    width_px = width * img_width
    height_px = height * img_height
    
    x1 = int(x_center_px - width_px / 2)
    y1 = int(y_center_px - height_px / 2)
    x2 = int(x_center_px + width_px / 2)
    y2 = int(y_center_px + height_px / 2)
    
    return x1, y1, x2, y2


def main():
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(exist_ok=True)
    
    images_dir = Path(DATASET_DIR) / "images" / "train"
    labels_dir = Path(DATASET_DIR) / "labels" / "train"
    
    image_files = sorted(list(images_dir.glob("train_*.jpg")))[:NUM_IMAGES]
    
    print(f"Traitement de {len(image_files)} images...")
    print(f"Sauvegarde dans le dossier: {OUTPUT_DIR}/")
    
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Erreur: {img_path.name}")
            continue
        
        img_height, img_width = img.shape[:2]
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                x1, y1, x2, y2 = yolo_to_bbox(x_center, y_center, width, height, img_width, img_height)
                cv2.rectangle(img, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)
                cv2.putText(img, "Sudoku Grid", (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_COLOR, TEXT_THICKNESS)
            
            print(f"{img_path.name} - {len(lines)} grille(s)")
        else:
            print(f"{img_path.name} - Pas de label")
        
        output_file = output_path / f"annotated_{img_path.name}"
        cv2.imwrite(str(output_file), img)
    
    print(f"Images sauvegardées dans {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
