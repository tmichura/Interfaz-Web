#!/usr/bin/env python3
"""
scripts/train.py — Entrenamiento desde línea de comandos.

Uso:
    python scripts/train.py
    python scripts/train.py --epochs 100 --batch 8 --base yolov8s.pt
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from dataset.manager import DatasetManager
from training.trainer import YOLOTrainer, TrainingError
from utils.logger import get_logger

log = get_logger("train")


def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo YOLO")
    parser.add_argument("--epochs", type=int,   default=config.YOLO_EPOCHS)
    parser.add_argument("--batch",  type=int,   default=config.YOLO_BATCH)
    parser.add_argument("--imgsz",  type=int,   default=config.YOLO_IMG_SIZE)
    parser.add_argument("--base",   type=str,   default=config.YOLO_BASE_MODEL,
                        help="yolov8n.pt | yolov8s.pt | yolov8m.pt | yolo11n.pt")
    parser.add_argument("--val-split", type=float, default=0.2)
    args = parser.parse_args()

    dm     = DatasetManager()
    counts = dm.count_images()
    total  = sum(counts.values())

    print(f"\n📁 Dataset: {counts}")

    if total == 0:
        print(
            "\n❌ No hay imágenes. Agregá con:\n"
            "   python scripts/add_images.py --dir ./fotos --class damaged_bottle\n"
            "\n   O mejor: usá el dataset real con bboxes ya incluido:\n"
            "   python scripts/train_bottle.py\n"
        )
        sys.exit(1)

    trainer = YOLOTrainer(dataset_manager=dm)

    print(f"🧠 Entrenando {args.epochs} épocas con {args.base}...\n")

    try:
        model_path = trainer.train(
            epochs=args.epochs,
            img_size=args.imgsz,
            batch=args.batch,
            base_model=args.base,
            val_split=args.val_split,
            on_progress=lambda info: print(f"   [{info.get('status')}] {info}"),
        )
        print(f"\n✅ Modelo guardado en: {model_path}\n")
    except TrainingError as e:
        print(f"\n❌ Error: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
