#!/usr/bin/env python3
"""
scripts/test_bottle.py — Evalúa el modelo actual contra el split de test
del dataset real (con métricas: precision, recall, mAP50, mAP50-95).

Uso:
    python scripts/test_bottle.py
    python scripts/test_bottle.py --model data/models/bottle_inspection_100ep/best.pt
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from training.trainer import YOLOTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Path al .pt (default: mejor disponible)")
    args = parser.parse_args()

    if not config.SOURCE_DATASET_YAML.exists():
        print(f"❌ No se encontró el dataset: {config.SOURCE_DATASET_YAML}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics no instalado: pip install ultralytics")
        sys.exit(1)

    trainer = YOLOTrainer()
    model_path = args.model or trainer.get_best_model_path()
    if not model_path:
        print("❌ No hay modelo disponible.")
        sys.exit(1)

    print(f"🔍 Modelo : {model_path}")
    print(f"📁 Dataset: {config.SOURCE_DATASET_YAML}\n")

    model = YOLO(str(model_path))
    metrics = model.val(data=str(config.SOURCE_DATASET_YAML), split="test")

    print("\n📊 Resultados sobre el set de test:")
    print(f"   Precision   : {metrics.box.mp:.3f}")
    print(f"   Recall      : {metrics.box.mr:.3f}")
    print(f"   mAP50       : {metrics.box.map50:.3f}")
    print(f"   mAP50-95    : {metrics.box.map:.3f}\n")


if __name__ == "__main__":
    main()
