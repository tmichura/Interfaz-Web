"""
robot/controller.py — Máquina de estados y lógica de navegación del Go2.

Flujo ante una detección de defecto (cualquier clase en config.BROKEN_CLASSES):
  CONNECTED → CENTERING → APPROACHING → STOPPING → SITTING_DOWN → CONNECTED

El método no_detection() resetea el contador de frames pero NO manda stop
en cada frame — solo si el robot estaba avanzando.
"""
import time
import threading
from enum import Enum, auto
from typing import Optional
import config
from robot.api_client import RobotAPIClient, RobotAPIError
from utils.logger import get_logger

log = get_logger("robot.controller")


class RobotState(Enum):
    IDLE         = auto()   # sin conexión establecida
    CONNECTING   = auto()
    CONNECTED    = auto()   # conectado, esperando detección
    CENTERING    = auto()   # girando para centrar objeto
    APPROACHING  = auto()   # avanzando hacia el objeto
    EXECUTING    = auto()   # stop + sitdown en progreso
    COOLDOWN     = auto()   # pausa post-sitdown antes de volver a CONNECTED
    ERROR        = auto()


# Estados en los que el robot está ejecutando movimiento autónomo
_BUSY_STATES = {RobotState.CENTERING, RobotState.APPROACHING, RobotState.EXECUTING, RobotState.COOLDOWN}


class RobotController:
    """
    Controlador de alto nivel thread-safe para el Go2.

    - Métodos llamados desde el hilo de visión: handle_detection, no_detection
    - Acciones de movimiento se ejecutan en un hilo separado para no bloquear visión
    """

    def __init__(self, client: Optional[RobotAPIClient] = None):
        self.client = client or RobotAPIClient()
        self.state  = RobotState.IDLE
        self._lock  = threading.Lock()
        self._was_approaching = False      # para saber si hay que parar en no_detection
        self._approach_frames = 0
        self._action_thread: Optional[threading.Thread] = None

        self.total_detections = 0
        self.total_sitdowns   = 0

    # ── Propiedades ───────────────────────────────────────────────

    @property
    def state_name(self) -> str:
        return self.state.name

    @property
    def is_busy(self) -> bool:
        return self.state in _BUSY_STATES

    @property
    def is_connected(self) -> bool:
        return self.state not in (RobotState.IDLE, RobotState.CONNECTING, RobotState.ERROR)

    # ── Conexión ─────────────────────────────────────────────────

    def connect(self) -> bool:
        with self._lock:
            self.state = RobotState.CONNECTING
        try:
            self.client.connect(robot_type="go2")
            with self._lock:
                self.state = RobotState.CONNECTED
            log.info("Robot conectado y listo.")
            return True
        except RobotAPIError as e:
            with self._lock:
                self.state = RobotState.ERROR
            log.error(f"Error al conectar: {e}")
            return False

    def disconnect(self) -> None:
        try:
            self.client.stop()
            self.client.disconnect()
        except Exception as e:
            log.warning(f"Ignorando error al desconectar: {e}")
        with self._lock:
            self.state = RobotState.IDLE

    def get_status(self) -> dict:
        try:
            return self.client.status()
        except RobotAPIError as e:
            return {"connection_state": "error", "error": str(e)}

    # ── Lógica de navegación ─────────────────────────────────────

    def handle_detection(self, bbox_center_x: int, frame_width: int, confidence: float) -> None:
        """
        Llamar por cada frame donde se detecta algún defecto (bad_cap,
        bad_label, cap_missing, label_missing o damaged_bottle).
        Si el robot está ocupado (ejecutando acción), se ignora.
        """
        if not self.is_connected or self.is_busy:
            return

        with self._lock:
            self.total_detections += 1

        offset = bbox_center_x - frame_width // 2

        if abs(offset) > config.CENTER_TOLERANCE_PX:
            # Objeto fuera de centro → girar
            self._approach_frames = 0
            self._launch(self._do_center, offset)
        else:
            # Objeto centrado → contar frames de aproximación
            self._approach_frames += 1
            if self._approach_frames >= config.APPROACH_FRAMES_NEEDED:
                self._approach_frames = 0
                self._launch(self._do_sequence)
            else:
                # Avanzar suavemente (sin lanzar hilo, es rápido)
                with self._lock:
                    self._was_approaching = True
                    if self.state == RobotState.CONNECTED:
                        self.state = RobotState.APPROACHING
                self._send_move(vx=config.APPROACH_SPEED)

    def no_detection(self) -> None:
        """
        Llamar cuando no hay detección en el frame actual.
        Solo manda stop si el robot estaba avanzando (APPROACHING sin hilo activo).
        """
        self._approach_frames = 0
        if self._was_approaching and not self.is_busy:
            self._was_approaching = False
            self._send_move(vx=0.0)  # stop suave (velocidad 0)
            with self._lock:
                if self.state == RobotState.APPROACHING:
                    self.state = RobotState.CONNECTED

    # ── Acciones asíncronas ───────────────────────────────────────

    def _launch(self, fn, *args) -> None:
        """Lanza fn en un hilo daemon. Ignora si ya hay uno corriendo."""
        if self._action_thread and self._action_thread.is_alive():
            return
        self._action_thread = threading.Thread(target=fn, args=args, daemon=True)
        self._action_thread.start()

    def _send_move(self, vx: float = 0.0, vy: float = 0.0, vyaw: float = 0.0) -> None:
        try:
            self.client.move(vx=vx, vy=vy, vyaw=vyaw)
        except RobotAPIError as e:
            log.warning(f"move() falló: {e}")

    def _do_center(self, offset: int) -> None:
        """Gira brevemente hacia el objeto."""
        with self._lock:
            self.state = RobotState.CENTERING
        direction = -1 if offset > 0 else 1
        try:
            self.client.move(vx=0.0, vy=0.0, vyaw=direction * config.TURN_SPEED)
            time.sleep(0.25)
            self.client.move(vx=0.0, vy=0.0, vyaw=0.0)  # parar giro
        except RobotAPIError as e:
            log.warning(f"Error al centrar: {e}")
        finally:
            with self._lock:
                if self.state == RobotState.CENTERING:
                    self.state = RobotState.CONNECTED

    def _do_sequence(self) -> None:
        """Secuencia completa: avanzar → stop → sitdown → cooldown."""
        log.info("Iniciando secuencia completa hacia objeto roto.")
        try:
            # 1. Avanzar un paso más
            with self._lock:
                self.state = RobotState.APPROACHING
            self.client.move(vx=config.APPROACH_SPEED)
            time.sleep(0.8)

            # 2. Stop
            with self._lock:
                self._was_approaching = False
            self.client.stop()
            time.sleep(config.SITDOWN_DELAY)

            # 3. Sitdown
            with self._lock:
                self.state = RobotState.EXECUTING
            self.client.sitdown()
            log.info("✅ /sitdown ejecutado.")
            with self._lock:
                self.total_sitdowns += 1

            # 4. Cooldown (no reaccionar a detecciones por 4 segundos)
            with self._lock:
                self.state = RobotState.COOLDOWN
            time.sleep(4.0)

        except RobotAPIError as e:
            log.error(f"Error en secuencia: {e}")
            with self._lock:
                self.state = RobotState.ERROR
            return
        finally:
            with self._lock:
                if self.state not in (RobotState.ERROR, RobotState.IDLE):
                    self.state = RobotState.CONNECTED

    # ── Comandos manuales ─────────────────────────────────────────

    def manual_stop(self) -> None:
        self._was_approaching = False
        try:
            self.client.stop()
        except Exception as e:
            log.warning(f"stop manual falló: {e}")
        with self._lock:
            if self.is_connected:
                self.state = RobotState.CONNECTED

    def manual_sitdown(self) -> None:
        if not self.is_busy:
            self._launch(self._do_sitdown_only)

    def _do_sitdown_only(self) -> None:
        with self._lock:
            self.state = RobotState.EXECUTING
        try:
            self.client.sitdown()
            time.sleep(2.0)
        except RobotAPIError as e:
            log.error(f"sitdown manual falló: {e}")
        finally:
            with self._lock:
                if self.state == RobotState.EXECUTING:
                    self.state = RobotState.CONNECTED
