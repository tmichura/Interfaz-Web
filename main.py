#!/usr/bin/env python3
"""
main.py — Punto de entrada del Go2 Vision System.

Crea el sistema UNA SOLA VEZ y lo pasa al dashboard.

Uso:
    python main.py                  # dashboard + robot + visión
    python main.py --no-robot       # dashboard + visión (sin conectar robot)
    python main.py --simulation     # fuerza modo simulación
    python main.py --no-dashboard   # solo CLI, sin web
"""
import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Go2 Vision System")
    parser.add_argument("--no-robot",     action="store_true", help="No conectar al robot")
    parser.add_argument("--no-dashboard", action="store_true", help="Sin dashboard web")
    parser.add_argument("--simulation",   action="store_true", help="Forzar modo simulación")
    parser.add_argument("--port",         type=int, default=None, help="Puerto del dashboard")
    args = parser.parse_args()

    if args.simulation:
        os.environ["SIMULATION_MODE"] = "true"
    if args.port:
        os.environ["DASHBOARD_PORT"] = str(args.port)

    import config
    from system import Go2VisionSystem
    from utils.logger import get_logger

    log = get_logger("main")
    log.info("=" * 55)
    log.info("  Go2 Vision System")
    log.info(f"  Modo : {'SIMULACIÓN' if config.SIMULATION_MODE else 'HARDWARE REAL'}")
    log.info(f"  API  : {config.ROBOT_API_URL}")
    if not args.no_dashboard:
        log.info(f"  Web  : http://{config.DASHBOARD_HOST}:{config.DASHBOARD_PORT}")
    log.info("=" * 55)

    system = Go2VisionSystem()
    system.start(connect_robot=not args.no_robot)

    if args.no_dashboard:
        import time
        log.info("Sistema corriendo sin dashboard. Ctrl+C para detener.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            system.stop()
        return

    from dashboard.app import create_app
    app = create_app(system)

    try:
        app.run(
            host=config.DASHBOARD_HOST,
            port=config.DASHBOARD_PORT,
            debug=False,
            threaded=True,
            use_reloader=False,
        )
    except KeyboardInterrupt:
        pass
    finally:
        system.stop()


if __name__ == "__main__":
    main()
