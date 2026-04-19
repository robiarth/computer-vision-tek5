from ultralytics import YOLO

WEIGHTS = "runs/detect/runs/detect/sudoku_grid/weights/best.pt"
CONF_THRES = 0.25
PAD_REDUCE = 0.01


def load_model(weights=WEIGHTS):
    return YOLO(weights)


def detect_grid(model, img_bgr, conf_thres=CONF_THRES, pad_reduce=PAD_REDUCE):
    """
    Détecte la grille sudoku dans img_bgr avec YOLO.
    Retourne (grid_img, bbox_crop, conf) ou (None, None, None) si non détectée.
    bbox_crop = (x1, y1, x2, y2) dans le repère du screenshot original.
    """
    results = model.predict(img_bgr, conf=conf_thres, verbose=False)
    boxes = results[0].boxes
    if len(boxes) == 0:
        return None, None, None
    idx = int(boxes.conf.argmax())
    x1, y1, x2, y2 = map(int, boxes.xyxy[idx].tolist())
    conf = float(boxes.conf[idx])
    dx = int((x2 - x1) * pad_reduce)
    dy = int((y2 - y1) * pad_reduce)
    x1c, y1c, x2c, y2c = x1 + dx, y1 + dy, x2 - dx, y2 - dy
    grid_img = img_bgr[y1c:y2c, x1c:x2c]
    return grid_img, (x1c, y1c, x2c, y2c), conf
