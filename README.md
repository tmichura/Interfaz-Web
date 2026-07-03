# 🐾 Go2 Vision System — Inspección de botellas

Sistema de visión artificial para el robot Unitree Go2 que detecta **defectos en botellas** usando YOLOv8. Cuando detecta un defecto: lo centra, avanza hacia él y ejecuta `sitdown`.

Construido sobre [unitree_robot_api](https://github.com/Horix89/unitree_robot_api). El modelo de detección viene de [IA_Grupo8](https://github.com/TomasCurti/IA_Grupo8) (100 épocas, ya entrenado e incluido).

---

## Modelo incluido

El proyecto ya trae un modelo entrenado y listo para usar en:
```
data/models/bottle_inspection_100ep/best.pt
```

**Clases detectadas:**

| Clase | Significado | ¿Cuenta como defecto? |
|-------|-------------|:---:|
| `bottle` | Botella en buen estado | No — es la clase "sana" |
| `bad_cap` | Tapa defectuosa | Sí |
| `bad_label` | Etiqueta defectuosa | Sí |
| `cap_missing` | Falta la tapa | Sí |
| `label_missing` | Falta la etiqueta | Sí |
| `damaged_bottle` | Botella dañada/rota | Sí |

El robot reacciona (se acerca + `sitdown`) ante **cualquiera** de las 5 clases de defecto. Se puede ajustar en `config.py` (`INTACT_CLASS` / `BROKEN_CLASSES`).

**Métricas del modelo (sobre test set):** Precision 91.4% · Recall 88.8% · mAP50 94.1% · mAP50-95 79.5%.

---

## Instalación rápida

```bash
git clone <este-repo>
cd go2_vision
bash setup.sh          # Linux/Mac
# o en Windows:
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

---

## Uso — ya tenés un modelo, arrancá directo

```bash
python main.py
# Abrí: http://localhost:5000
```

El sistema carga automáticamente el `best.pt` más reciente en `data/models/`. No hace falta entrenar nada para empezar a probar.

---

## Reentrenar / mejorar el modelo

Hay **dos datasets distintos** en el proyecto, para dos flujos distintos:

### 1. Dataset real con bounding boxes (recomendado)

Viene incluido en `data/source_dataset/BottleInspectionDataset/` — 1257 imágenes de train, 225 de valid, 147 de test, con cajas delimitadoras reales (no "toda la imagen").

```bash
python scripts/train_bottle.py                # fine-tune desde el modelo actual
python scripts/train_bottle.py --epochs 100    # más épocas
python scripts/train_bottle.py --from-scratch  # arranca de yolov8n.pt

python scripts/test_bottle.py                  # evaluar métricas sobre el test set
```

### 2. Agregar fotos sueltas rápido (dashboard o CLI)

Para sumar casos nuevos sin etiquetar cajas a mano — asume que el objeto ocupa toda la imagen (menos preciso, útil para casos simples):

```bash
python scripts/add_images.py --dir ./fotos --class damaged_bottle
python scripts/add_images.py --list

python scripts/train.py   # entrena con DatasetManager (bbox=imagen completa)
```

O desde el dashboard, sección **Dataset** → subís imágenes → **Entrenar**.

---

## Scripts disponibles

| Script | Descripción |
|--------|-------------|
| `scripts/train_bottle.py` | Reentrenar con el dataset real (bboxes reales) |
| `scripts/test_bottle.py` | Evaluar métricas sobre el test set |
| `scripts/add_images.py` | Agregar fotos sueltas al dataset rápido |
| `scripts/train.py` | Entrenar con el dataset rápido (DatasetManager) |
| `scripts/infer.py` | Inferencia sobre imagen/video/cámara |
| `scripts/test_connection.py` | Probar conexión con la API del robot |

---

## Configuración (.env)

```env
ROBOT_API_URL=http://localhost:8000   # URL de unitree_robot_api
SIMULATION_MODE=true                  # false para hardware real
CAMERA_SOURCE=0                       # 0=webcam, o ruta a video
YOLO_EPOCHS=50
```

---

## Dashboard web (`http://localhost:5000`)

- 📷 Video en vivo con bounding boxes de las 6 clases
- 📊 Stats en tiempo real (frames, detecciones, sitdowns)
- 🔍 Detecciones del frame actual con barras de confianza
- 🤖 Control manual del robot
- 📁 Upload de imágenes al dataset rápido
- 🧠 Lanzar entrenamiento
- 🖼 Galería de evidencias guardadas
- 📋 Historial de detecciones

---

## Arquitectura

```
main.py
  └── Go2VisionSystem (system.py)
        ├── VisionEngine     — captura + inferencia YOLO (2 threads)
        ├── RobotController  — máquina de estados + navegación
        ├── RobotAPIClient   — HTTP client para unitree_robot_api
        ├── DatasetManager   — gestión de imágenes rápidas
        └── YOLOTrainer      — entrenamiento con ultralytics
```

**Flujo de navegación ante detección de un defecto:**
```
CONNECTED → CENTERING (gira para centrar) → APPROACHING (avanza)
  → EXECUTING (stop + sitdown) → COOLDOWN (4s pausa) → CONNECTED
```

`Detection.is_broken` es `True` si la clase detectada está en `config.BROKEN_CLASSES` (todo excepto `bottle`). El robot reacciona ante la detección de mayor confianza entre todas las clases de defecto presentes en el frame.

---

## Agregar/cambiar clases

Editar `config.py`:

```python
CLASSES = ["bottle", "bad_cap", "bad_label", "cap_missing", "label_missing", "damaged_bottle", "nueva_clase"]
INTACT_CLASS = "bottle"   # la única clase que NO dispara al robot
```

`BROKEN_CLASSES` se recalcula solo (todo menos `INTACT_CLASS`). Después hay que reentrenar con imágenes de la clase nueva.

---

## Docker

```bash
docker-compose up           # modo simulación
SIMULATION_MODE=false ROBOT_API_URL=http://192.168.x.x:8000 docker-compose up
```

---

## Integración con unitree_robot_api

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoints usados: `POST /auth/token`, `POST /connect`, `POST /disconnect`, `GET /status`, `POST /move`, `POST /stop`, `POST /sitdown`.

---

## Troubleshooting

| Problema | Solución |
|----------|----------|
| "No se pudo abrir la cámara" | Cambiar `CAMERA_SOURCE=1` o usar ruta a video |
| "Error de conexión a la API" | Verificar `ROBOT_API_URL` o `SIMULATION_MODE=true` |
| Quiero mejores métricas | `python scripts/train_bottle.py --epochs 100` |
| El robot no reacciona | Verificar que la clase detectada esté en `BROKEN_CLASSES` |
