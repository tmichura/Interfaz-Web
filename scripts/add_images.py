#!/usr/bin/env python3
"""
scripts/add_images.py — Agrega imágenes al dataset.

Uso:
    python scripts/add_images.py --list
    python scripts/add_images.py --dir ./fotos_defectuosas --class damaged_bottle
    python scripts/add_images.py --file botella.jpg --class bottle

Nota: estas imágenes se etiquetan con bbox = imagen completa (no una caja
real). Para entrenar con bounding boxes reales usá el dataset en
data/source_dataset/ y scripts/train_bottle.py en su lugar.
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from dataset.manager import DatasetManager, IMG_EXTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir",   help="Directorio con imágenes")
    parser.add_argument("--file",  help="Imagen individual")
    parser.add_argument("--class", dest="cls", default=config.CLASSES[0], choices=config.CLASSES)
    parser.add_argument("--list",  action="store_true", help="Ver conteo actual")
    args = parser.parse_args()

    dm = DatasetManager()

    if args.list:
        counts = dm.count_images()
        print("\n📁 Dataset actual:")
        for cls, n in counts.items():
            bar = "█" * min(n, 40)
            print(f"   {cls:20s} {n:4d}  {bar}")
        print()
        return

    added = errors = 0

    sources = []
    if args.file:
        sources = [Path(args.file)]
    elif args.dir:
        d = Path(args.dir)
        if not d.is_dir():
            print(f"❌ No existe el directorio: {d}")
            sys.exit(1)
        sources = [p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS]
        print(f"📷 {len(sources)} imágenes encontradas en {d}")
    else:
        parser.print_help()
        return

    for src in sources:
        try:
            dest = dm.add_image(src, args.cls)
            print(f"  ✅ {src.name}")
            added += 1
        except Exception as e:
            print(f"  ❌ {src.name}: {e}")
            errors += 1

    print(f"\n📊 {added} agregadas, {errors} errores.\n")


if __name__ == "__main__":
    main()
