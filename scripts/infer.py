#!/usr/bin/env python3
"""
scripts/infer.py — Inferencia sobre imagen, directorio, video o cámara.

Uso:
    python scripts/infer.py --source imagen.jpg --show
    python scripts/infer.py --source 0 --show
    python scripts/infer.py --source ./fotos --save
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import config
from training.trainer import YOLOTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--model",  default=None)
    parser.add_argument("--conf",   type=float, default=config.YOLO_CONFIDENCE)
    parser.add_argument("--show",   action="store_true")
    parser.add_argument("--save",   action="store_true")
    parser.add_argument("--output", default=str(config.EVIDENCE_DIR))
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics no instalado: pip install ultralytics")
        sys.exit(1)

    trainer    = YOLOTrainer()
    model_path = args.model or trainer.get_best_model_path()

    if not model_path:
        print("❌ Sin modelo disponible. Entrenando primero:\n   python scripts/train.py")
        sys.exit(1)

    model  = YOLO(str(model_path))
    source = args.source
    try:
        source = int(source)
    except ValueError:
        pass

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"🔍 Modelo: {model_path}")
    print(f"📷 Fuente: {source}\n")

    counts = {c: 0 for c in config.CLASSES}

    for i, result in enumerate(model.predict(source=source, conf=args.conf, stream=True, verbose=False)):
        names = result.names
        for box in (result.boxes or []):
            cls = names[int(box.cls[0])]
            counts[cls] = counts.get(cls, 0) + 1

        if args.show:
            frame = result.plot()
            cv2.imshow("Inferencia Go2", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.save:
            frame = result.plot()
            cv2.imwrite(str(out_dir / f"infer_{i:05d}.jpg"), frame)

    if args.show:
        cv2.destroyAllWindows()

    print(f"\n📊 Resultado:")
    for cls, n in counts.items():
        tag = "✅" if cls == config.INTACT_CLASS else "⚠️ "
        print(f"   {tag} {cls:16s}: {n}")
    print()


if __name__ == "__main__":
    main()
