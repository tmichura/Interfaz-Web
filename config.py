"""
config.py — Configuración central via variables de entorno.
Siempre importar este módulo para leer configuración, nunca os.getenv directo.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Raíz del proyecto = directorio donde está este archivo
ROOT = Path(__file__).parent.resolve()

# Cargar .env primero, luego .env.example como fallback
load_dotenv(ROOT / ".env", override=False)
load_dotenv(ROOT / ".env.example", override=False)


def _bool(key: str, default: bool) -> bool:
    return os.getenv(key, "true" if default else "false").lower() in ("1", "true", "yes")

def _int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default

def _float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


# ── Robot API ────────────────────────────────────────────────────
ROBOT_API_URL:  str = os.getenv("ROBOT_API_URL",  "http://localhost:8000")
ROBOT_USERNAME: str = os.getenv("ROBOT_USERNAME", "admin")
ROBOT_PASSWORD: str = os.getenv("ROBOT_PASSWORD", "changeme")
SIMULATION_MODE: bool = _bool("SIMULATION_MODE", True)

# ── Cámara ───────────────────────────────────────────────────────
_cam = os.getenv("CAMERA_SOURCE", "0")
try:
    CAMERA_SOURCE: int | str = int(_cam)
except ValueError:
    CAMERA_SOURCE = _cam  # path a archivo/video

CAMERA_WIDTH:  int = _int("CAMERA_WIDTH",  640)
CAMERA_HEIGHT: int = _int("CAMERA_HEIGHT", 480)
CAPTURE_FPS:   int = _int("CAPTURE_FPS",   15)

# ── YOLO ─────────────────────────────────────────────────────────
YOLO_BASE_MODEL:   str   = os.getenv("YOLO_BASE_MODEL", "yolov8n.pt")
YOLO_CONFIDENCE:   float = _float("YOLO_CONFIDENCE", 0.55)
YOLO_IOU:          float = _float("YOLO_IOU",        0.45)
YOLO_IMG_SIZE:     int   = _int("YOLO_IMG_SIZE",      640)
YOLO_EPOCHS:       int   = _int("YOLO_EPOCHS",        50)
YOLO_BATCH:        int   = _int("YOLO_BATCH",         16)

# ── Navegación del robot ─────────────────────────────────────────
APPROACH_SPEED:          float = _float("APPROACH_SPEED",          0.20)
TURN_SPEED:              float = _float("TURN_SPEED",              0.40)
CENTER_TOLERANCE_PX:     int   = _int("CENTER_TOLERANCE_PX",       60)
APPROACH_FRAMES_NEEDED:  int   = _int("APPROACH_FRAMES_NEEDED",    30)
SITDOWN_DELAY:           float = _float("SITDOWN_DELAY",           1.5)

# ── Dashboard ────────────────────────────────────────────────────
DASHBOARD_HOST:       str = os.getenv("DASHBOARD_HOST",       "127.0.0.1")
DASHBOARD_PORT:       int = _int("DASHBOARD_PORT",             5000)
DASHBOARD_SECRET_KEY: str = os.getenv("DASHBOARD_SECRET_KEY", "dev-only-change-in-prod")

# ── Paths (siempre relativos a ROOT) ─────────────────────────────
DATA_DIR:     Path = ROOT / os.getenv("DATA_SUBDIR",     "data")
DATASETS_DIR: Path = DATA_DIR / "datasets"
MODELS_DIR:   Path = DATA_DIR / "models"
EVIDENCE_DIR: Path = DATA_DIR / "evidence"
LOGS_DIR:     Path = DATA_DIR / "logs"

for _d in (DATASETS_DIR, MODELS_DIR, EVIDENCE_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Clases del modelo ────────────────────────────────────────────
# Modelo: inspección de botellas (importado de IA_Grupo8 / TomasCurti).
# Para agregar clases nuevas, modificar esta lista y reentrenar.
CLASSES: list[str] = [
    "bottle",           # botella en buen estado
    "bad_cap",          # tapa defectuosa
    "bad_label",        # etiqueta defectuosa
    "cap_missing",      # falta la tapa
    "label_missing",    # falta la etiqueta
    "damaged_bottle",   # botella dañada/rota
]

# Clase "sana" — el resto de CLASSES se considera defecto/rota.
INTACT_CLASS: str = "bottle"

# Todas las clases que representan algún tipo de defecto.
# El robot reacciona (se acerca + sitdown) ante cualquiera de estas.
BROKEN_CLASSES: list[str] = [c for c in CLASSES if c != INTACT_CLASS]

# Compat: mantenido por si algo referencia una sola "clase rota" (deprecado,
# usar BROKEN_CLASSES en su lugar). Apunta al defecto más grave.
BROKEN_CLASS: str = "damaged_bottle"

# Dataset de origen con bounding boxes reales (train/valid/test + data.yaml).
# Generado por IA_Grupo8/Scripts/merge_datasets.py. Se usa para reentrenar
# el modelo con datos reales en vez del "bbox de imagen completa" que arma
# DatasetManager para clases agregadas rápido desde el dashboard.
SOURCE_DATASET_DIR: Path = DATA_DIR / "source_dataset" / "BottleInspectionDataset"
SOURCE_DATASET_YAML: Path = SOURCE_DATASET_DIR / "data.yaml"
