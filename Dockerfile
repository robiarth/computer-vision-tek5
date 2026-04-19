# Image de base légère avec Python 3.10
FROM python:3.10-slim

# Dépendances système pour OpenCV (libGL, libGLib)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Installer les dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir ultralytics easyocr fastapi uvicorn[standard]

# Copier le code source et les ressources nécessaires à l'API
COPY src/         src/
COPY templates/   templates/
COPY runs/        runs/
COPY api.py       api.py

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
