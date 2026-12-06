import os
import datetime
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2
import time
import base64
import numpy as np
import requests
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()

RENDER_URL = os.getenv("RENDER_URL")
API_KEY = os.getenv("API_KEY")
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"

CLASES_INTERES = {"person": "Persona", "dog": "Perro", "cat": "Gato"}
modelo_yolo = YOLO("yolov8n.pt")

def obtener_cooldown():
    hora = datetime.datetime.now().hour
    # De noche (23:00 a 07:00) captura cada 8s; de día cada 25s
    return 8 if (hora >= 23 or hora < 7) else 25

def capturar_frame_hd(url_sub, frame_respaldo):
    """Abre un instante el canal MAIN en alta definición solo cuando hay detección."""
    url_main = url_sub.replace("/sub/", "/main/")
    cap_hd = cv2.VideoCapture(url_main, cv2.CAP_FFMPEG)
    frame_hd = None
    for _ in range(5):
        ret, f = cap_hd.read()
        if ret and f is not None:
            frame_hd = f
    cap_hd.release()
    return frame_hd if frame_hd is not None else frame_respaldo

def preparar_imagen_dual(frame, box_norm):
    """Crea una imagen panorámica + zoom al sujeto detectado en calidad alta (90%)."""
    h, w, _ = frame.shape
    x1, y1, x2, y2 = box_norm
    px1 = max(0, int((x1 - 0.05) * w))
    py1 = max(0, int((y1 - 0.05) * h))
    px2 = min(w, int((x2 + 0.05) * w))
    py2 = min(h, int((y2 + 0.05) * h))

    recorte = frame[py1:py2, px1:px2]
    vista_general = cv2.resize(frame, (800, 450))

    if recorte.size > 0:
        # Ajusta el recorte a alto 450px manteniendo proporción
        rh, rw, _ = recorte.shape
        nuevo_ancho = max(120, min(400, int(rw * (450 / rh))))
        recorte_res = cv2.resize(recorte, (nuevo_ancho, 450))
        combinada = np.hstack((vista_general, recorte_res))
    else:
        combinada = vista_general

    _, buffer = cv2.imencode(".jpg", combinada, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return base64.b64encode(buffer).decode("utf-8")

def describir_con_ia(img_b64, lente):
    hora = datetime.datetime.now().hour
    es_dia = 7 <= hora <= 20
    contexto_luz = (
        "Es de día con luz natural: indica con precisión los colores exactos de la ropa (polera/chaqueta, pantalón, calzado), cabello y si lleva mochila o algún objeto."
        if es_dia else
        "Es de noche: si la imagen está en blanco y negro (infrarrojo), no inventes colores; describe contraste (ropa clara/oscura), tipo de prenda, dirección y acción."
    )

    prompt = (
        f"Cámara de seguridad ({lente}). La imagen muestra la escena completa a la izquierda y un acercamiento al sujeto a la derecha. "
        f"{contexto_luz} Responde en español, directo al grano, máximo 2 líneas."
    )

    payload = {
        "model": "qwen2.5-vl-3b-instruct",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
            ]
        }],
        "temperature": 0.15,
        "max_tokens": 130
    }
    try:
        r = requests.post(LM_STUDIO_URL, json=payload, timeout=30)
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"Detección confirmada por YOLOv8 (LM Studio error: {e})"

urls = {
    "Lente Superior (Patio)": os.getenv("RTSP_URL_1"),
    "Lente Inferior (PT)": os.getenv("RTSP_URL_2"),
}
camaras = {nombre: cv2.VideoCapture(url, cv2.CAP_FFMPEG) for nombre, url in urls.items()}
ultimo_envio = 0

print("Vigilancia HD híbrida activa en ambos lentes de la Ezviz H9c...", flush=True)

while True:
    for nombre_lente, cap in camaras.items():
        ret, frame = cap.read()

        if not ret or frame is None:
            cap.release()
            time.sleep(2)
            camaras[nombre_lente] = cv2.VideoCapture(urls[nombre_lente], cv2.CAP_FFMPEG)
            continue

        if time.time() - ultimo_envio < obtener_cooldown():
            continue

        resultados = modelo_yolo(frame, verbose=False)[0]
        detectado = None
        box_norm = None

        for box in resultados.boxes:
            conf = float(box.conf[0])
            clase_en = modelo_yolo.names[int(box.cls[0])]
            if clase_en in CLASES_INTERES and conf > 0.60:
                detectado = CLASES_INTERES[clase_en]
                box_norm = box.xyxyn[0].tolist()
                break

        if detectado:
            print(f"[{nombre_lente}] Detectado: {detectado}. Capturando foto HD y consultando IA...", flush=True)
            frame_hd = capturar_frame_hd(urls[nombre_lente], frame)
            img_b64 = preparar_imagen_dual(frame_hd, box_norm)
            descripcion = describir_con_ia(img_b64, nombre_lente)
            print(f"IA: {descripcion}", flush=True)

            try:
                resp = requests.post(
                    RENDER_URL,
                    json={
                        "lente": nombre_lente,
                        "tipo_objeto": detectado,
                        "descripcion": descripcion,
                        "imagen_base64": img_b64
                    },
                    headers={"x-api-key": API_KEY},
                    timeout=45
                )
                if resp.status_code == 200:
                    print("Guardado en Neon/Render correctamente.", flush=True)
                    ultimo_envio = time.time()
                else:
                    print("Error HTTP en Render:", resp.status_code, resp.text, flush=True)
            except Exception as e:
                print("Error enviando a Render:", e, flush=True)
