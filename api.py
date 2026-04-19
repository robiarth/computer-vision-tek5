"""
API FastAPI — POST /extract : reçoit une image, retourne la grille 9x9.
"""

import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import JSONResponse

from src.yolo import load_model, detect_grid
from src.matching import load_templates, extract_grid
from src.ocr import init_reader, extract_grid_easyocr

app = FastAPI(title="Sudoku Extractor")

_model = load_model()
_templates = load_templates()
_reader = None 


@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
    method: str = Query("matching", enum=["matching", "easyocr"]),
):
    """
    Reçoit une image (JPEG/PNG), détecte la grille, extrait les chiffres.
    Paramètre method : "matching" (défaut) ou "easyocr".
    Retourne { grid: [[int, ...], ...], confidence: float }.
    """
    global _reader

    data = await file.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse({"error": "image invalide ou format non supporté"}, status_code=400)

    grid_img, _bbox, conf = detect_grid(_model, img)
    if grid_img is None:
        return JSONResponse({"error": "grille sudoku non détectée dans l'image"}, status_code=422)

    if method == "matching":
        if _templates is None:
            return JSONResponse({"error": "templates manquants, lancer step4a d'abord"}, status_code=500)
        grid = extract_grid(grid_img, _templates)
    else:
        if _reader is None:
            _reader = init_reader()
        grid = extract_grid_easyocr(grid_img, _reader)

    return {"grid": grid.tolist(), "confidence": round(conf, 4)}
