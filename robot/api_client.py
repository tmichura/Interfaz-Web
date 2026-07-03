"""
robot/api_client.py — Cliente HTTP para la API REST del Unitree Go2.

Soporta autenticación JWT con refresco automático.
En SIMULATION_MODE=true todas las llamadas retornan respuestas fake.
"""
import time
import requests
from typing import Optional
import config
from utils.logger import get_logger

log = get_logger("robot.api_client")

# Tiempo de buffer antes de considerar el token expirado (segundos)
_TOKEN_BUFFER = 60


class RobotAPIError(Exception):
    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


class RobotAPIClient:
    def __init__(
        self,
        base_url:   str  = config.ROBOT_API_URL,
        username:   str  = config.ROBOT_USERNAME,
        password:   str  = config.ROBOT_PASSWORD,
        simulation: bool = config.SIMULATION_MODE,
        timeout:    float = 5.0,
    ):
        self.base_url   = base_url.rstrip("/")
        self.username   = username
        self.password   = password
        self.simulation = simulation
        self.timeout    = timeout

        self._token: Optional[str] = None
        self._token_exp: float = 0.0
        self._session = requests.Session()
        self._session.headers["Content-Type"] = "application/json"

    # ── Autenticación ────────────────────────────────────────────

    def _login(self) -> None:
        if self.simulation:
            self._token = "mock-jwt"
            self._token_exp = time.time() + 3600
            return
        try:
            r = self._session.post(
                f"{self.base_url}/auth/token",
                json={"identifier": self.username, "password": self.password},
                timeout=self.timeout,
            )
            r.raise_for_status()
            self._token = r.json()["access_token"]
            self._token_exp = time.time() + 55 * 60  # 55 min
        except requests.RequestException as e:
            raise RobotAPIError(f"Login fallido: {e}")

    def _ensure_auth(self) -> None:
        if not self._token or time.time() >= self._token_exp - _TOKEN_BUFFER:
            self._login()
        self._session.headers["Authorization"] = f"Bearer {self._token}"

    # ── Requests ─────────────────────────────────────────────────

    def _req(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        if self.simulation:
            return self._mock(path, body)

        self._ensure_auth()
        url = f"{self.base_url}{path}"
        try:
            r = self._session.request(method, url, json=body, timeout=self.timeout)
            # Reintento único si el token venció mid-request
            if r.status_code == 401:
                self._token = None
                self._ensure_auth()
                r = self._session.request(method, url, json=body, timeout=self.timeout)
            if not r.ok:
                raise RobotAPIError(f"HTTP {r.status_code} en {path}: {r.text}", r.status_code)
            return r.json()
        except requests.ConnectionError:
            raise RobotAPIError(
                f"Sin conexión a {self.base_url}. "
                "¿Está corriendo unitree_robot_api? "
                "Activá SIMULATION_MODE=true para pruebas."
            )
        except requests.Timeout:
            raise RobotAPIError(f"Timeout en {path}")

    # ── Mock responses ────────────────────────────────────────────

    _MOCK_CONNECTED = {
        "connection_state": "connected",
        "robot_type": "go2",
        "network_interface": "mock",
        "connected_at": "2026-01-01T00:00:00",
        "last_error": None,
    }

    def _mock(self, path: str, body: Optional[dict]) -> dict:
        log.debug(f"[MOCK] {path} {body}")
        if path == "/status":
            return self._MOCK_CONNECTED
        return {"success": True}

    # ── Endpoints públicos ────────────────────────────────────────

    def connect(self, robot_type: str = "go2") -> dict:
        result = self._req("POST", "/connect", {"robot_type": robot_type})
        log.info(f"Robot conectado: {result}")
        return result

    def disconnect(self) -> dict:
        result = self._req("POST", "/disconnect")
        log.info("Robot desconectado.")
        return result

    def status(self) -> dict:
        return self._req("GET", "/status")

    def move(self, vx: float = 0.0, vy: float = 0.0, vyaw: float = 0.0) -> dict:
        # Clamping a rangos válidos de la API
        vx   = max(-1.0, min(1.0,     vx))
        vy   = max(-1.0, min(1.0,     vy))
        vyaw = max(-3.14, min(3.14,   vyaw))
        return self._req("POST", "/move", {"vx": vx, "vy": vy, "vyaw": vyaw})

    def stop(self) -> dict:
        return self._req("POST", "/stop")

    def sitdown(self) -> dict:
        log.info("Ejecutando /sitdown")
        return self._req("POST", "/sitdown")

    def standup(self) -> dict:
        return self._req("POST", "/standup")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.disconnect()
        except Exception:
            pass
        self._session.close()
