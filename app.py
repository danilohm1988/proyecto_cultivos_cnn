import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "modelo_cultivos.keras"
CLASSES_PATH = BASE_DIR / "artifacts" / "clases.json"
HTML_PATH = BASE_DIR / "index.html"
IMG_SIZE = (224, 224)

RECOMENDACIONES = {
    "healthy": "Hoja sana. Mantener monitoreo preventivo y buen manejo del cultivo.",
    "early_blight": "Posible tizón temprano (Alternaria). Retirar hojas afectadas y evaluar control fitosanitario.",
    "late_blight": "Posible tizón tardío (Phytophthora infestans). Atención urgente: aislar focos y aplicar manejo preventivo/curativo.",
}

app = FastAPI(
    title="API Detección de Enfermedades en Cultivos de Papa",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model: tf.keras.Model | None = None
class_names: list[str] = []


def normalizar_clave(nombre_clase: str) -> str:
    return (
        str(nombre_clase)
        .strip()
        .lower()
        .replace("potato_", "")
        .replace("___", "_")
        .replace("__", "_")
        .replace(" ", "_")
    )


@app.on_event("startup")
def cargar_modelo_y_clases() -> None:
    global model, class_names

    if not MODEL_PATH.exists():
        raise RuntimeError(f"No se encontró el modelo en: {MODEL_PATH}")
    if not CLASSES_PATH.exists():
        raise RuntimeError(f"No se encontró clases.json en: {CLASSES_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    if isinstance(loaded, dict):
        # Si viene como {"0": "early_blight", ...} o {"early_blight": 0, ...}
        if all(str(k).isdigit() for k in loaded.keys()):
            class_names = [loaded[str(i)] for i in sorted(int(k) for k in loaded.keys())]
        else:
            class_names = [k for k, _ in sorted(loaded.items(), key=lambda item: item[1])]
    elif isinstance(loaded, list):
        class_names = [str(c) for c in loaded]
    else:
        raise RuntimeError("Formato no válido en clases.json")


def preparar_imagen(contenido_bytes: bytes) -> np.ndarray:
    try:
        imagen = Image.open(io.BytesIO(contenido_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="El archivo subido no es una imagen válida.") from exc

    imagen_redimensionada = imagen.resize(IMG_SIZE)
    arreglo = np.asarray(imagen_redimensionada, dtype=np.float32)
    # Nota: train.py ya incluye mobilenet_v2.preprocess_input dentro del modelo
    return np.expand_dims(arreglo, axis=0)


@app.get("/")
def inicio() -> Any:
    if HTML_PATH.exists():
        return FileResponse(HTML_PATH)
    return {
        "mensaje": "API activa",
        "endpoints": ["/health", "/predict", "/docs"],
        "clases": class_names,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "classes": class_names,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if model is None or not class_names:
        raise HTTPException(status_code=500, detail="El modelo no está cargado.")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Debe enviar un archivo de imagen.")

    contenido = await file.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")

    lote_imagen = preparar_imagen(contenido)
    predicciones = model.predict(lote_imagen, verbose=0)[0]

    indice_max = int(np.argmax(predicciones))
    clase_predicha = class_names[indice_max]
    confianza = float(predicciones[indice_max])

    probabilidades = {
        class_names[i]: round(float(predicciones[i]), 6)
        for i in range(len(class_names))
    }

    clave_norm = normalizar_clave(clase_predicha)
    recomendacion = RECOMENDACIONES.get(
        clave_norm,
        "Realizar inspección agronómica complementaria en campo.",
    )

    resultado = {
        "filename": file.filename,
        "predicted_class": clase_predicha,
        "confidence": round(confianza, 6),
        "confidence_pct": round(confianza * 100, 2),
        "probabilities": probabilidades,
        "recommendation": recomendacion,
    }
    return JSONResponse(content=resultado)