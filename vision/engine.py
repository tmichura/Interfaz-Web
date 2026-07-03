"""
vision/engine.py — Motor de visión: captura de cámara + inferencia YOLO.

Dos hilos independientes:
  - _camera_loop:    captura frames y los pone en una queue
  - _inference_loop: saca frames de la queue y corre YOLO

Si no hay cámara, el motor sigue corriendo y retorna un frame placeholder.
"""
import cv2
from datetime import datetime
import threading
import queue
import time
from pathlib import Path
from typing import Optional, Callable
import numpy as np
import config
from utils.logger import get_logger

log = get_logger("vision.engine")


class Detection:
    """Una detección individual de YOLO."""

    __slots__ = (
        "class_name", "confidence", "bbox",
        "center_x", "center_y", "frame_w", "frame_h", "timestamp",
    )

    def __init__(
        self,
        class_name: str,
        confidence: float,
        bbox: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ):
        self.class_name = class_name
        self.confidence = confidence
        self.bbox       = bbox
        x1, y1, x2, y2 = bbox
        self.center_x   = (x1 + x2) // 2
        self.center_y   = (y1 + y2) // 2
        self.frame_w    = frame_w
        self.frame_h    = frame_h
        self.timestamp  = time.strftime("%Y-%m-%dT%H:%M:%S")

    @property
    def is_broken(self) -> bool:
        return self.class_name in config.BROKEN_CLASSES

    def to_dict(self) -> dict:
        return {
            "class_name":  self.class_name,
            "confidence":  round(self.confidence, 3),
            "bbox":        list(self.bbox),
            "bbox_center": [self.center_x, self.center_y],
            "frame_size":  [self.frame_w, self.frame_h],
            "timestamp":   self.timestamp,
        }


def _make_placeholder(msg: str = "Sin señal de cámara") -> np.ndarray:
    """Frame negro con texto para cuando no hay cámara."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, msg, (80, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 80), 2)
    cv2.putText(img, "SIMULATION MODE" if config.SIMULATION_MODE else "Verificá la cámara",
                (120, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1)
    return img


class VisionEngine:
    """
    Motor de visión con dos hilos independientes.
    Thread-safe: el estado compartido se protege con un lock.
    """

    def __init__(
        self,
        model_path:   Optional[Path] = None,
        evidence_dir: Path = config.EVIDENCE_DIR,
        on_detection: Optional[Callable[[list[Detection]], None]] = None,
    ):
        self.model_path   = Path(model_path) if model_path else None
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.on_detection = on_detection

        self._model   = None
        self._running = False
        self._cam_ok  = False

        self._frame_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._lock = threading.Lock()

        self._latest_frame:     Optional[np.ndarray]  = None
        self._latest_annotated: Optional[np.ndarray]  = None
        self._latest_dets:      list[Detection]        = []

        # Historial circular (últimas 200 detecciones)
        self._history: list[dict] = []

        # Estadísticas
        self.frames_processed = 0
        self.detections_total = 0
        self.broken_total     = 0

    # ── Modelo ───────────────────────────────────────────────────

    def load_model(self, path: Optional[Path | str] = None) -> bool:
        p = Path(path) if path else self.model_path
        if not p or not p.exists():
            log.warning(f"Modelo no encontrado: {p}")
            return False
        try:
            from ultralytics import YOLO
            self._model    = YOLO(str(p))
            self.model_path = p
            log.info(f"Modelo cargado: {p}")
            return True
        except Exception as e:
            log.error(f"Error cargando modelo: {e}")
            return False

    # ── Lifecycle ─────────────────────────────────────────────────

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        threading.Thread(target=self._camera_loop,    daemon=True, name="cam").start()
        threading.Thread(target=self._inference_loop, daemon=True, name="infer").start()
        log.info("VisionEngine iniciado.")

    def stop(self) -> None:
        self._running = False
        log.info("VisionEngine detenido.")

    # ── Hilos internos ────────────────────────────────────────────

    def _camera_loop(self) -> None:
        source = config.CAMERA_SOURCE
        log.info(f"Abriendo cámara: {source!r}")
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            log.warning(f"No se pudo abrir la cámara {source!r}. Usando placeholder.")
            self._cam_ok = False
            placeholder = _make_placeholder()
            while self._running:
                with self._lock:
                    self._latest_frame = placeholder
                try:
                    self._frame_q.put_nowait(placeholder)
                except queue.Full:
                    pass
                time.sleep(1.0 / config.CAPTURE_FPS)
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self._cam_ok = True
        log.info("Cámara abierta.")

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    log.debug("Frame vacío — fin de video o error de cámara.")
                    time.sleep(0.1)
                    continue
                with self._lock:
                    self._latest_frame = frame
                try:
                    self._frame_q.put_nowait(frame)
                except queue.Full:
                    pass
                time.sleep(1.0 / config.CAPTURE_FPS)
        finally:
            cap.release()

    def _inference_loop(self) -> None:
        while self._running:
            try:
                frame = self._frame_q.get(timeout=1.0)
            except queue.Empty:
                continue

            if self._model is None:
                # Sin modelo: mostrar frame crudo con aviso
                annotated = frame.copy()
                cv2.putText(
                    annotated, "Sin modelo — entrenando primero",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2,
                )
                with self._lock:
                    self._latest_annotated = annotated
                    self._latest_dets = []
                    self.frames_processed += 1
                continue

            try:
                dets, annotated = self._run_yolo(frame)
            except Exception as e:
                log.error(f"Error en inferencia: {e}")
                continue

            with self._lock:
                self._latest_annotated = annotated
                self._latest_dets      = dets
                self.frames_processed += 1
                if dets:
                    self.detections_total += len(dets)
                    self.broken_total     += sum(1 for d in dets if d.is_broken)

            # Historial
            if dets:
                with self._lock:
                    self._history.extend(d.to_dict() for d in dets)
                    if len(self._history) > 200:
                        self._history = self._history[-200:]

                # Guardar evidencia para objetos rotos
                for d in dets:
                    if d.is_broken:
                        self._save_evidence(annotated, d)

                # Callback al sistema
                if self.on_detection:
                    try:
                        self.on_detection(dets)
                    except Exception as e:
                        log.warning(f"on_detection callback falló: {e}")
            else:
                if self.on_detection:
                    try:
                        self.on_detection([])
                    except Exception:
                        pass

    # ── YOLO ─────────────────────────────────────────────────────

    def _run_yolo(self, frame: np.ndarray) -> tuple[list[Detection], np.ndarray]:
        h, w = frame.shape[:2]
        results = self._model.predict(
            source=frame,
            conf=config.YOLO_CONFIDENCE,
            iou=config.YOLO_IOU,
            imgsz=config.YOLO_IMG_SIZE,
            verbose=False,
        )
        dets: list[Detection] = []
        annotated = frame.copy()

        if not results:
            return dets, annotated

        res   = results[0]
        names = res.names

        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                d = Detection(
                    class_name=names.get(cls_id, f"cls_{cls_id}"),
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    frame_w=w,
                    frame_h=h,
                )
                dets.append(d)

                # Anotar frame
                color = (0, 0, 255) if d.is_broken else (0, 200, 80)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"{d.class_name} {conf:.0%}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(annotated, (x1, y1 - lh - 6), (x1 + lw + 4, y1), color, -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

                # Línea al centro
                cv2.line(annotated, (w // 2, h), (d.center_x, d.center_y), color, 1, cv2.LINE_AA)

        # Línea central de referencia
        cv2.line(annotated, (w // 2, 0), (w // 2, h), (60, 60, 60), 1)

        return dets, annotated

    # ── Evidencia ─────────────────────────────────────────────────

    def _save_evidence(self, frame: np.ndarray, det: Detection) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"{ts}_{det.class_name}_{det.confidence:.2f}.jpg"
        path = self.evidence_dir / name
        cv2.imwrite(str(path), frame)
        log.info(f"Evidencia guardada: {name}")

    # ── API pública ───────────────────────────────────────────────

    def get_frame_jpeg(self) -> bytes:
        """Retorna el último frame anotado como JPEG. Nunca falla."""
        with self._lock:
            frame = self._latest_annotated or self._latest_frame
        if frame is None:
            frame = _make_placeholder()
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes()

    def get_latest_detections(self) -> list[dict]:
        with self._lock:
            return [d.to_dict() for d in self._latest_dets]

    def get_history(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(reversed(self._history[-limit:]))

    def get_stats(self) -> dict:
        return {
            "running":          self._running,
            "camera_ok":        self._cam_ok,
            "model_loaded":     self._model is not None,
            "model_path":       str(self.model_path) if self.model_path else None,
            "frames_processed": self.frames_processed,
            "detections_total": self.detections_total,
            "broken_total":     self.broken_total,
        }
