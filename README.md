# Ezviz H9c Local AI Monitor (`vigilante.py`)

Cliente local en Python para monitoreo inteligente de cámara dual-lens **Ezviz H9c** mediante inferencia en borde y almacenamiento en la nube.

## Flujo de procesamiento
1. **Detección continua ligera:** Lectura RTSP en `sub/av_stream` con **YOLOv8n** (`person`, `dog`, `cat`).
2. **Captura HD bajo demanda:** Apertura instantánea de `main/av_stream` y generación de imagen dual (plano general + recorte del sujeto).
3. **Análisis visual local:** Consulta a **Qwen2.5-VL-3B-Instruct** vía API local de **LM Studio** (`127.0.0.1:1234`) con prompt adaptado a luz día/noche.
4. **Persistencia en nube:** Envío autenticado por `x-api-key` hacia el backend FastAPI en Render + PostgreSQL (Neon).
