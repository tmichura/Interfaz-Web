"""
dashboard/app.py — Flask app del Go2 Vision System.

El sistema (Go2VisionSystem) se instancia en main.py y se inyecta
aquí vía create_app(system). Así no hay imports circulares ni
instanciaciones al importar el módulo.
"""
import time
import threading
from pathlib import Path

from flask import Flask, jsonify, request, Response, send_file, render_template

import config
from utils.logger import get_logger

log = get_logger("dashboard")


def create_app(system) -> Flask:
    """
    Factory que recibe la instancia del sistema ya construida.
    Evita cualquier side-effect al importar este módulo.
    """
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.secret_key = config.DASHBOARD_SECRET_KEY

    # ── Vistas ───────────────────────────────────────────────────

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            classes=config.CLASSES,
            intact_class=config.INTACT_CLASS,
            default_epochs=config.YOLO_EPOCHS,
        )

    # ── API: estado ───────────────────────────────────────────────

    @app.get("/api/status")
    def api_status():
        return jsonify(system.get_status())

    @app.get("/api/detections")
    def api_detections():
        return jsonify(system.get_latest_detections())

    @app.get("/api/history")
    def api_history():
        limit = min(int(request.args.get("limit", 50)), 200)
        return jsonify(system.get_history(limit))

    @app.get("/api/models")
    def api_models():
        return jsonify(system.trainer.list_models())

    @app.get("/api/dataset")
    def api_dataset():
        return jsonify(system.dm.count_images())

    # ── API: evidencias ───────────────────────────────────────────

    @app.get("/api/evidence")
    def api_evidence():
        files = sorted(
            [f.name for f in Path(config.EVIDENCE_DIR).glob("*.jpg")],
            reverse=True,
        )
        return jsonify(files)

    @app.get("/evidence/<filename>")
    def serve_evidence(filename: str):
        path = Path(config.EVIDENCE_DIR) / Path(filename).name  # sanitize
        if not path.exists():
            return "", 404
        return send_file(str(path), mimetype="image/jpeg")

    # ── API: video stream MJPEG ───────────────────────────────────

    def _frame_generator():
        while True:
            jpeg = system.get_frame_jpeg()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
            time.sleep(1.0 / config.CAPTURE_FPS)

    @app.get("/api/stream")
    def api_stream():
        return Response(
            _frame_generator(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    # ── API: upload de imágenes ───────────────────────────────────

    @app.post("/api/upload")
    def api_upload():
        if "file" not in request.files:
            return jsonify({"success": False, "error": "Falta el campo 'file'"}), 400

        f          = request.files["file"]
        class_name = request.form.get("class_name", config.CLASSES[0])

        if not f.filename:
            return jsonify({"success": False, "error": "Nombre de archivo vacío"}), 400

        try:
            dest = system.dm.add_image_bytes(f.read(), f.filename, class_name)
            return jsonify({"success": True, "path": str(dest)})
        except ValueError as e:
            return jsonify({"success": False, "error": str(e)}), 400
        except Exception as e:
            log.error(f"Error en upload: {e}")
            return jsonify({"success": False, "error": "Error interno"}), 500

    # ── API: entrenamiento ────────────────────────────────────────

    @app.post("/api/train")
    def api_train():
        if system.trainer.is_training:
            return jsonify({"success": False, "error": "Ya hay un entrenamiento en curso"}), 409

        body   = request.get_json(silent=True) or {}
        epochs = int(body.get("epochs", config.YOLO_EPOCHS))

        def _run():
            try:
                model_path = system.trainer.train(epochs=epochs)
                log.info(f"Entrenamiento completado: {model_path}")
                # Recargar modelo en el VisionEngine automáticamente
                system.vision.load_model(model_path)
            except Exception as e:
                log.error(f"Entrenamiento falló: {e}")

        threading.Thread(target=_run, daemon=True, name="train").start()
        return jsonify({"success": True, "message": "Entrenamiento iniciado"})

    # ── API: control del robot ────────────────────────────────────

    @app.post("/api/robot/connect")
    def api_robot_connect():
        ok = system.robot.connect()
        return jsonify({"success": ok})

    @app.post("/api/robot/disconnect")
    def api_robot_disconnect():
        system.robot.disconnect()
        return jsonify({"success": True})

    @app.post("/api/robot/stop")
    def api_robot_stop():
        system.robot.manual_stop()
        return jsonify({"success": True})

    @app.post("/api/robot/sitdown")
    def api_robot_sitdown():
        system.robot.manual_sitdown()
        return jsonify({"success": True})

    return app
