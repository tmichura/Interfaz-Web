#!/usr/bin/env python3
"""
scripts/train_bottle.py — Reentrena el modelo de inspección de botellas
usando el dataset ORIGINAL con bounding boxes reales (no el dataset
"whole-image" que arma DatasetManager para clases agregadas rápido
desde el dashboard).

Este es el dataset que viene de IA_Grupo8/Scripts/merge_datasets.py:
  data/source_dataset/BottleInspectionDataset/
    train/images, train/labels
    valid/images, valid/labels
    test/images,  test/labels
    data.yaml

Uso:
    python scripts/train_bottle.py                  # continúa desde el modelo ya entrenado
    python scripts/train_bottle.py --epochs 50
    python scripts/train_bottle.py --from-scratch    # arranca desde yolov8n.pt en vez de fine-tune
"""
import sys
import argparse
import shutil
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from training.trainer import YOLOTrainer


def main():
    parser = argparse.ArgumentParser(description="Entrenar/reentrenar modelo de botellas")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch",  type=int, default=config.YOLO_BATCH)
    parser.add_argument("--imgsz",  type=int, default=config.YOLO_IMG_SIZE)
    parser.add_argument(
        "--from-scratch", action="store_true",
        help="Entrenar desde yolov8n.pt en vez de continuar desde el modelo ya entrenado"
    )
    args = parser.parse_args()

    if not config.SOURCE_DATASET_YAML.exists():
        print(f"\n❌ No se encontró el dataset en: {config.SOURCE_DATASET_YAML}")
        print("   Verificá que exista data/source_dataset/BottleInspectionDataset/data.yaml\n")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics no instalado: pip install ultralytics")
        sys.exit(1)

    trainer = YOLOTrainer()

    if args.from_scratch:
        base = config.YOLO_BASE_MODEL
        print(f"🆕 Entrenando desde cero con base {base}")
    else:
        existing = trainer.get_best_model_path()
        base = str(existing) if existing else config.YOLO_BASE_MODEL
        print(f"🔄 Continuando entrenamiento (fine-tune) desde: {base}")

    print(f"📁 Dataset : {config.SOURCE_DATASET_YAML}")
    print(f"🧠 Épocas  : {args.epochs}  |  Batch: {args.batch}  |  Img: {args.imgsz}\n")

    model = YOLO(base)

    run_name = f"bottle_run_{int(time.time())}"
    run_dir = config.MODELS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model.train(
        data=str(config.SOURCE_DATASET_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(run_dir),
        name="weights",
        exist_ok=True,
        verbose=True,
    )

    weights_dir = run_dir / "weights" / "weights"
    for fname in ("best.pt", "last.pt"):
        src = weights_dir / fname
        if src.exists():
            shutil.copy2(src, run_dir / fname)

    meta = {
        "run_name": run_name,
        "base_model": base,
        "epochs": args.epochs,
        "img_size": args.imgsz,
        "batch": args.batch,
        "classes": config.CLASSES,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "scripts/train_bottle.py (dataset real con bboxes)",
    }
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    best = run_dir / "best.pt"
    print(f"\n✅ Modelo guardado en: {best}\n")
    print("El sistema lo va a usar automáticamente la próxima vez que arranque")
    print("(siempre carga el best.pt más reciente).\n")


if __name__ == "__main__":
    main()
