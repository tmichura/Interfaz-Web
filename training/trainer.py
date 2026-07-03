"""
training/trainer.py — Entrenamiento YOLO con transfer learning.
"""
import json
import shutil
import time
from pathlib import Path
from typing import Optional, Callable
import config
from dataset.manager import DatasetManager
from utils.logger import get_logger

log = get_logger("training.trainer")


class TrainingError(Exception):
    pass


class YOLOTrainer:
    def __init__(
        self,
        models_dir:      Path = config.MODELS_DIR,
        dataset_manager: Optional[DatasetManager] = None,
    ):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.dm = dataset_manager or DatasetManager()
        self._training = False

    # ── Modelos disponibles ───────────────────────────────────────

    def get_best_model_path(self) -> Optional[Path]:
        """Retorna el best.pt más reciente de todos los runs."""
        candidates = sorted(
            self.models_dir.glob("*/best.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    def list_models(self) -> list[dict]:
        result = []
        for meta_file in sorted(self.models_dir.glob("*/metadata.json")):
            try:
                meta = json.loads(meta_file.read_text())
                run_dir = meta_file.parent
                meta["best_pt"]  = str(run_dir / "best.pt")  if (run_dir / "best.pt").exists()  else None
                meta["last_pt"]  = str(run_dir / "last.pt")  if (run_dir / "last.pt").exists()  else None
                result.append(meta)
            except Exception:
                pass
        return list(reversed(result))  # más reciente primero

    # ── Entrenamiento ─────────────────────────────────────────────

    def train(
        self,
        epochs:     int   = config.YOLO_EPOCHS,
        img_size:   int   = config.YOLO_IMG_SIZE,
        batch:      int   = config.YOLO_BATCH,
        base_model: str   = config.YOLO_BASE_MODEL,
        val_split:  float = 0.2,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> Path:
        """
        Entrena con transfer learning desde base_model.
        Retorna el path al best.pt generado.
        """
        if self._training:
            raise TrainingError("Ya hay un entrenamiento en curso.")

        try:
            from ultralytics import YOLO
        except ImportError:
            raise TrainingError("Ultralytics no instalado: pip install ultralytics")

        self._training = True

        def _progress(info: dict):
            log.info(f"[train] {info}")
            if on_progress:
                try:
                    on_progress(info)
                except Exception:
                    pass

        try:
            # 1. Preparar dataset
            _progress({"status": "preparing_dataset"})
            yaml_path = self.dm.prepare_yolo_dataset(val_split=val_split)

            counts = self.dm.count_images()
            log.info(f"Imágenes: {counts}")

            # 2. Directorio del run
            run_name = f"run_{int(time.time())}"
            run_dir  = self.models_dir / run_name
            run_dir.mkdir()

            # 3. Cargar modelo base
            _progress({"status": "loading_base_model", "model": base_model})
            model = YOLO(base_model)

            # 4. Entrenar
            _progress({"status": "training", "epochs": epochs})
            log.info(f"Entrenando {epochs} épocas, batch={batch}, imgsz={img_size}")

            model.train(
                data=str(yaml_path),
                epochs=epochs,
                imgsz=img_size,
                batch=batch,
                project=str(run_dir),
                name="weights",
                exist_ok=True,
                verbose=False,
            )

            # 5. Copiar pesos al nivel del run
            weights_dir = run_dir / "weights" / "weights"
            for fname in ("best.pt", "last.pt"):
                src = weights_dir / fname
                if src.exists():
                    shutil.copy2(src, run_dir / fname)

            # 6. Metadata
            meta = {
                "run_name":   run_name,
                "base_model": base_model,
                "epochs":     epochs,
                "img_size":   img_size,
                "batch":      batch,
                "classes":    config.CLASSES,
                "counts":     counts,
                "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

            best = run_dir / "best.pt"
            log.info(f"✅ Entrenamiento completado → {best}")
            _progress({"status": "completed", "model_path": str(best)})
            return best

        except Exception as e:
            _progress({"status": "error", "error": str(e)})
            raise TrainingError(str(e)) from e
        finally:
            self._training = False

    @property
    def is_training(self) -> bool:
        return self._training
