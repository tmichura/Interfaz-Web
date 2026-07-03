"""
dataset/manager.py — Gestión de imágenes del dataset rápido (whole-image).

Estructura en disco:
  data/datasets/
    <clase_1>/ ...  imágenes crudas (+ .txt labels opcionales)
    <clase_n>/
    yolo/            generado por prepare_yolo_dataset()
      images/train|val/
      labels/train|val/
      dataset.yaml
"""
import random
import shutil
from pathlib import Path
from typing import Optional
import config
from utils.logger import get_logger

log = get_logger("dataset.manager")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DatasetManager:
    def __init__(self, datasets_dir: Path = config.DATASETS_DIR):
        self.root     = Path(datasets_dir)
        self.yolo_dir = self.root / "yolo"
        self.classes  = config.CLASSES
        for cls in self.classes:
            (self.root / cls).mkdir(parents=True, exist_ok=True)

    # ── Imágenes ─────────────────────────────────────────────────

    def add_image(self, src: str | Path, class_name: str) -> Path:
        self._validate_class(class_name)
        src = Path(src)
        if not src.exists():
            raise FileNotFoundError(src)
        dest = self._unique_path(self.root / class_name, src.name)
        shutil.copy2(src, dest)
        log.info(f"Imagen agregada: {dest}")
        return dest

    def add_image_bytes(self, data: bytes, filename: str, class_name: str) -> Path:
        self._validate_class(class_name)
        dest = self._unique_path(self.root / class_name, filename)
        dest.write_bytes(data)
        log.info(f"Imagen (upload) guardada: {dest}")
        return dest

    def delete_image(self, class_name: str, filename: str) -> bool:
        p = self.root / class_name / filename
        if p.exists():
            p.unlink()
            return True
        return False

    def count_images(self) -> dict[str, int]:
        return {cls: len(self._images(cls)) for cls in self.classes}

    def _images(self, class_name: str) -> list[Path]:
        d = self.root / class_name
        return [p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS] if d.exists() else []

    # ── Preparación para YOLO ─────────────────────────────────────

    def prepare_yolo_dataset(self, val_split: float = 0.2, seed: int = 42) -> Path:
        """
        Genera estructura yolo/ lista para entrenar con Ultralytics.
        Retorna el path a dataset.yaml.
        Las imágenes sin .txt de label reciben bbox completo automático.
        """
        random.seed(seed)
        counts = self.count_images()
        total  = sum(counts.values())
        if total == 0:
            raise ValueError("No hay imágenes. Agregá con scripts/add_images.py o el dashboard.")

        if self.yolo_dir.exists():
            shutil.rmtree(self.yolo_dir)
        for split in ("train", "val"):
            (self.yolo_dir / "images" / split).mkdir(parents=True)
            (self.yolo_dir / "labels" / split).mkdir(parents=True)

        stats = {"train": 0, "val": 0}
        for cls_id, cls_name in enumerate(self.classes):
            imgs = self._images(cls_name)
            if not imgs:
                log.warning(f"Clase '{cls_name}' sin imágenes — se omite.")
                continue
            random.shuffle(imgs)
            n_val = max(1, int(len(imgs) * val_split)) if len(imgs) > 1 else 0
            for split, batch in (("val", imgs[:n_val]), ("train", imgs[n_val:])):
                for img in batch:
                    shutil.copy2(img, self.yolo_dir / "images" / split / img.name)
                    label_src = img.with_suffix(".txt")
                    label_dst = self.yolo_dir / "labels" / split / img.with_suffix(".txt").name
                    if label_src.exists():
                        shutil.copy2(label_src, label_dst)
                    else:
                        label_dst.write_text(f"{cls_id} 0.5 0.5 1.0 1.0\n")
                    stats[split] += 1

        yaml_path = self._write_yaml()
        log.info(f"Dataset YOLO listo: train={stats['train']} val={stats['val']} → {yaml_path}")
        return yaml_path

    def _write_yaml(self) -> Path:
        p = self.yolo_dir / "dataset.yaml"
        p.write_text(
            f"path: {self.yolo_dir.resolve()}\n"
            f"train: images/train\n"
            f"val:   images/val\n"
            f"nc: {len(self.classes)}\n"
            f"names: {self.classes}\n"
        )
        return p

    def get_yaml_path(self) -> Optional[Path]:
        p = self.yolo_dir / "dataset.yaml"
        return p if p.exists() else None

    # ── Helpers ───────────────────────────────────────────────────

    def _validate_class(self, name: str) -> None:
        if name not in self.classes:
            raise ValueError(f"Clase '{name}' inválida. Disponibles: {self.classes}")

    @staticmethod
    def _unique_path(directory: Path, filename: str) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / filename
        n = 1
        while dest.exists():
            stem, suf = Path(filename).stem, Path(filename).suffix
            dest = directory / f"{stem}_{n}{suf}"
            n += 1
        return dest
