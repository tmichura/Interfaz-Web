"""
system.py — Orquestador del sistema.

Conecta VisionEngine ↔ RobotController y expone una API simple
para el dashboard y el CLI.
"""
from pathlib import Path
from typing import Optional
import config
from vision.engine import VisionEngine, Detection
from robot.api_client import RobotAPIClient
from robot.controller import RobotController
from training.trainer import YOLOTrainer
from dataset.manager import DatasetManager
from utils.logger import get_logger

log = get_logger("system")


class Go2VisionSystem:
    """
    Instanciar una sola vez por proceso (singleton lógico).
    El dashboard lo crea en su módulo y lo pasa a los handlers.
    """

    def __init__(self):
        self.dm      = DatasetManager()
        self.trainer = YOLOTrainer(dataset_manager=self.dm)
        self.client  = RobotAPIClient()
        self.robot   = RobotController(client=self.client)
        self.vision  = VisionEngine(on_detection=self._on_detection)
        self._started = False

    # ── Lifecycle ─────────────────────────────────────────────────

    def start(self, connect_robot: bool = True) -> None:
        if self._started:
            return

        log.info(f"Iniciando sistema — modo {'SIMULACIÓN' if config.SIMULATION_MODE else 'HARDWARE'}")

        # Cargar mejor modelo disponible
        best = self.trainer.get_best_model_path()
        if best:
            self.vision.load_model(best)
        else:
            log.warning("Sin modelo entrenado. Usá 'python scripts/train.py' o el dashboard.")

        # Conectar robot
        if connect_robot:
            ok = self.robot.connect()
            if not ok:
                log.warning("Robot no disponible — solo visión activa.")

        self.vision.start()
        self._started = True
        log.info("✅ Sistema listo.")

    def stop(self) -> None:
        self.vision.stop()
        if self.robot.is_connected:
            self.robot.disconnect()
        self._started = False
        log.info("Sistema detenido.")

    # ── Callback de detecciones ───────────────────────────────────

    def _on_detection(self, detections: list[Detection]) -> None:
        if not detections:
            self.robot.no_detection()
            return

        broken = [d for d in detections if d.is_broken]
        if not broken:
            self.robot.no_detection()
            return

        # El más confiable y más central
        target = max(broken, key=lambda d: d.confidence)
        self.robot.handle_detection(
            bbox_center_x=target.center_x,
            frame_width=target.frame_w,
            confidence=target.confidence,
        )

    # ── API de estado ─────────────────────────────────────────────

    def get_status(self) -> dict:
        return {
            "started":         self._started,
            "simulation_mode": config.SIMULATION_MODE,
            "robot_state":     self.robot.state_name,
            "robot_api":       self.robot.get_status(),
            "vision":          self.vision.get_stats(),
            "robot_stats": {
                "total_detections": self.robot.total_detections,
                "total_sitdowns":   self.robot.total_sitdowns,
            },
            "dataset":          self.dm.count_images(),
            "models_available": len(self.trainer.list_models()),
            "training_active":  self.trainer.is_training,
        }

    def get_frame_jpeg(self) -> bytes:
        return self.vision.get_frame_jpeg()

    def get_latest_detections(self) -> list[dict]:
        return self.vision.get_latest_detections()

    def get_history(self, limit: int = 50) -> list[dict]:
        return self.vision.get_history(limit)
