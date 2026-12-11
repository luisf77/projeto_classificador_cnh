import gc
from io import BytesIO
import os
from typing import Optional

# Reduz uso de threads e logs antes de carregar bibliotecas pesadas
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

app = FastAPI(title="API Classificador de CNH - IFNMG", version="2.2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

IMG_SIZE_CNN = (224, 224)
CLASSES_CNN = ["digital", "fisica", "invalido"]
CAMINHO_CNN = os.path.join(MODELS_DIR, "melhor_modelo_efficientnetb0.keras")

# Caches preguiçosos (só carregam quando o respectivo modo é usado)
_modelo_cnn = None
_arte_classico = None


def _carregar_cnn():
    global _modelo_cnn
    if _modelo_cnn is not None:
        return _modelo_cnn

    if not os.path.exists(CAMINHO_CNN):
        raise HTTPException(
            status_code=503,
            detail=f"Modelo EfficientNetB0 não encontrado em '{CAMINHO_CNN}'.",
        )

    import tensorflow as tf

    _modelo_cnn = tf.keras.models.load_model(CAMINHO_CNN, compile=False)
    return _modelo_cnn


def _carregar_classico():
    global _arte_classico
    if _arte_classico is not None:
        return _arte_classico

    try:
        modelo = joblib.load(os.path.join(MODELS_DIR, "melhor_modelo.pkl"))
        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        k_best = joblib.load(os.path.join(MODELS_DIR, "feature_selector.pkl"))
        le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Erro ao carregar artefatos clássicos em models/: {e}",
        )

    _arte_classico = (modelo, scaler, k_best, le)
    return _arte_classico


@app.get("/")
def home():
    return {
        "status": "Servidor da API de CNH funcionando com sucesso! 🚀",
        "modos_disponiveis": ["imagem", "features_classicas", "ambos"],
        "arquivos_presentes": {
            "efficientnetb0_keras": os.path.exists(CAMINHO_CNN),
            "melhor_modelo_pkl": os.path.exists(os.path.join(MODELS_DIR, "melhor_modelo.pkl")),
        },
    }


def prever_deep_learning(image_bytes: bytes) -> dict:
    modelo_cnn = _carregar_cnn()

    img_pil = Image.open(BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE_CNN)
    entrada = np.expand_dims(np.asarray(img_pil, dtype=np.float32), axis=0)

    probs = modelo_cnn(entrada, training=False).numpy()[0]
    idx = int(np.argmax(probs))

    del img_pil, entrada
    gc.collect()

    return {
        "abordagem": "deep_learning",
        "arquitetura": "EfficientNetB0",
        "tipo_cnh": CLASSES_CNN[idx].upper(),
        "confianca_percentual": round(float(probs[idx]) * 100, 2),
        "probabilidades_detalhadas": {
            cls_name: round(float(probs[i]) * 100, 2)
            for i, cls_name in enumerate(CLASSES_CNN)
        },
    }


def _extrair_73_features_bgr(imagem: np.ndarray) -> np.ndarray:
    import cv2
    from skimage.feature import local_binary_pattern

    img = cv2.resize(imagem, (400, 300))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    features = []

    for canal in range(3):
        hist = cv2.calcHist([img], [canal], None, [8], [0, 256]).flatten()
        total = hist.sum()
        if total > 0:
            hist = hist / total
        features.extend(hist.astype(float).tolist())

    for canal in range(3):
        hist_hsv = cv2.calcHist([hsv], [canal], None, [8], [0, 256]).flatten()
        total_hsv = hist_hsv.sum()
        if total_hsv > 0:
            hist_hsv = hist_hsv / total_hsv
        features.extend(hist_hsv.astype(float).tolist())

    for canal in range(3):
        features.append(float(np.mean(img[:, :, canal])))
        features.append(float(np.std(img[:, :, canal])))

    for canal in range(3):
        features.append(float(np.mean(hsv[:, :, canal])))
        features.append(float(np.std(hsv[:, :, canal])))

    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(gray, n_points, radius, method="uniform")
    hist_lbp, _ = np.histogram(lbp, bins=10, range=(0, n_points + 2), density=True)
    features.extend(hist_lbp.astype(float).tolist())

    edges = cv2.Canny(gray, 50, 150)
    features.extend([
        float(np.mean(edges)),
        float(np.std(edges)),
        float(np.count_nonzero(edges)),
    ])

    return np.array(features, dtype=np.float64).reshape(1, -1)


def prever_features_classicas(image_bytes: bytes) -> dict:
    import cv2

    modelo_classico, scaler, k_best, le = _carregar_classico()

    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=400,
            detail="Não foi possível decodificar a imagem enviada.",
        )

    features_brutas = _extrair_73_features_bgr(img)
    features_selecionadas = k_best.transform(features_brutas)

    if type(modelo_classico).__name__ == "SVC":
        if scaler is None:
            raise HTTPException(status_code=503, detail="Scaler não carregado para SVC.")
        entrada_modelo = scaler.transform(features_selecionadas)
    else:
        entrada_modelo = features_selecionadas

    pred_idx = modelo_classico.predict(entrada_modelo)[0]
    probabilidades = modelo_classico.predict_proba(entrada_modelo)[0]
    classe_predita = le.inverse_transform([pred_idx])[0]
    confianca = float(probabilidades[pred_idx] * 100)

    del nparr, img, features_brutas, features_selecionadas, entrada_modelo
    gc.collect()

    return {
        "abordagem": "features_classicas",
        "arquitetura": type(modelo_classico).__name__,
        "tipo_cnh": str(classe_predita).upper(),
        "confianca_percentual": round(confianca, 2),
        "probabilidades_detalhadas": {
            str(le.classes_[i]): round(float(probabilidades[i]) * 100, 2)
            for i in range(len(le.classes_))
        },
    }


@app.post("/classificar")
async def classificar(
    modo: str = Form("ambos", description="Escolha entre: imagem, features_classicas ou ambos"),
    imagem: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
):
    modo_limpo = modo.strip().lower()
    if modo_limpo not in {"imagem", "features_classicas", "ambos"}:
        raise HTTPException(
            status_code=400,
            detail="Modo inválido. Use 'imagem', 'features_classicas' ou 'ambos'.",
        )

    arquivo_imagem = imagem or file
    if arquivo_imagem is None:
        raise HTTPException(status_code=400, detail="Envie um arquivo de imagem.")

    contents = await arquivo_imagem.read()
    if not contents:
        raise HTTPException(status_code=400, detail="O arquivo de imagem enviado está vazio.")

    if modo_limpo == "imagem":
        return {
            "modo": "imagem",
            "resultado": prever_deep_learning(contents),
        }

    if modo_limpo == "features_classicas":
        return {
            "modo": "features_classicas",
            "resultado": prever_features_classicas(contents),
        }

    return {
        "modo": "ambos",
        "resultado_imagem": prever_deep_learning(contents),
        "resultado_features_classicas": prever_features_classicas(contents),
    }