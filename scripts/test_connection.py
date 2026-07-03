#!/usr/bin/env python3
"""
scripts/test_connection.py — Prueba todos los endpoints de la API del robot.

Uso:
    python scripts/test_connection.py
    python scripts/test_connection.py --url http://192.168.1.100:8000 --no-sim
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from robot.api_client import RobotAPIClient, RobotAPIError


def test(label: str, fn):
    try:
        result = fn()
        print(f"  ✅ {label}: {result}")
        return True
    except RobotAPIError as e:
        print(f"  ❌ {label}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",      default=config.ROBOT_API_URL)
    parser.add_argument("--user",     default=config.ROBOT_USERNAME)
    parser.add_argument("--password", default=config.ROBOT_PASSWORD)
    parser.add_argument("--no-sim",   action="store_true", help="Usar hardware real (no simulación)")
    args = parser.parse_args()

    sim = not args.no_sim
    print(f"\n🔌 Test de conexión")
    print(f"   URL  : {args.url}")
    print(f"   Modo : {'SIMULACIÓN' if sim else 'HARDWARE REAL'}\n")

    client = RobotAPIClient(
        base_url=args.url, username=args.user, password=args.password, simulation=sim
    )

    results = [
        test("connect",    lambda: client.connect("go2")),
        test("status",     lambda: client.status()),
        test("move(vx=.1)",lambda: client.move(vx=0.1)),
        test("stop",       lambda: client.stop()),
        test("sitdown",    lambda: client.sitdown()),
        test("disconnect", lambda: client.disconnect()),
    ]

    passed = sum(results)
    print(f"\n{'✅' if passed == len(results) else '⚠'} {passed}/{len(results)} tests OK\n")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
