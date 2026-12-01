#!/usr/bin/env python3
"""Prepara el dataset individual (train/test por clase) a partir de tableros 2×4.

Lee las capturas 2×4 generadas (PNG + JSON emparejados) en `capturas/train/` y
`capturas/test/` (o descomprime un ZIP exportado por el generador), recorta los
8 casilleros con OpenCV y los organiza en:
  dataset/train/<clase>/
  dataset/test/<clase>/
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from tablero_2x4 import (
    COLUMNS,
    ROWS,
    TOTAL_SLOTS,
    extract_slots_from_board,
    read_image,
    save_image,
)

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
DEFAULT_CAPTURAS = PROJECT_ROOT / "capturas"
DEFAULT_DATASET = PROJECT_ROOT / "dataset"
VALID_CLASSES = {"casco", "chaleco", "guante", "bota"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def extract_zip_if_given(zip_path: Path, capturas_dir: Path) -> None:
    if not zip_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo ZIP: {zip_path}")
    capturas_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            parts = rel.parts
            if parts and parts[0] == "capturas":
                rel = Path(*parts[1:])
            target = (capturas_dir / rel).resolve()
            if not str(target).startswith(str(capturas_dir.resolve())):
                raise ValueError(f"Ruta insegura dentro del ZIP: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
    print(f"ZIP extraído en: {capturas_dir}")


def load_board_labels(json_path: Path) -> tuple[dict[int, str], dict[str, Any]]:
    data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    slots = data.get("slots")
    if not isinstance(slots, list) or len(slots) != TOTAL_SLOTS:
        raise ValueError(f"{json_path.name}: se esperaban {TOTAL_SLOTS} posiciones en 'slots'.")

    by_slot: dict[int, str] = {}
    for item in slots:
        slot_num = int(item["slot"])
        if slot_num < 1 or slot_num > TOTAL_SLOTS or slot_num in by_slot:
            raise ValueError(f"{json_path.name}: casillero inválido o duplicado: {slot_num}")
        class_id = str(item.get("class_id", "")).strip()
        if not class_id:
            raise ValueError(f"{json_path.name}: el casillero {slot_num} no tiene class_id.")
        by_slot[slot_num] = class_id

    if set(by_slot) != set(range(1, TOTAL_SLOTS + 1)):
        raise ValueError(f"{json_path.name}: faltan casilleros en el rango 1–{TOTAL_SLOTS}.")
    return by_slot, data.get("grid", {})


def find_pairs(split_dir: Path) -> list[tuple[Path, Path]]:
    if not split_dir.is_dir():
        return []
    images = sorted(
        p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    pairs: list[tuple[Path, Path]] = []
    for img_path in images:
        json_path = img_path.with_suffix(".json")
        if not json_path.is_file():
            raise FileNotFoundError(
                f"Falta el JSON de referencia para {img_path.name}: esperado {json_path.name}"
            )
        pairs.append((img_path, json_path))
    return pairs


def process_split(
    split: str,
    pairs: list[tuple[Path, Path]],
    dataset_dir: Path,
    manual: bool,
) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    counts: Counter = Counter()

    for img_path, json_path in pairs:
        by_slot, grid_meta = load_board_labels(json_path)
        image = read_image(img_path)
        crops, _ = extract_slots_from_board(image, grid_meta=grid_meta, manual=manual)

        for slot_num in range(1, TOTAL_SLOTS + 1):
            class_id = by_slot[slot_num]
            if class_id == "empty":
                print(f"  AVISO ({img_path.name} casillero {slot_num:02d}): marcado como 'empty', se omite del dataset de 4 clases.")
                continue
            if class_id not in VALID_CLASSES:
                raise ValueError(
                    f"{json_path.name} casillero {slot_num}: clase desconocida '{class_id}'. "
                    f"Se esperaban: {sorted(VALID_CLASSES)}"
                )

            crop = crops[slot_num - 1]
            out_path = dataset_dir / split / class_id / f"{img_path.stem}_slot_{slot_num:02d}.png"
            save_image(out_path, crop)
            counts[class_id] += 1
            rows.append({
                "split": split,
                "capture_id": img_path.stem,
                "slot": slot_num,
                "row": (slot_num - 1) // COLUMNS + 1,
                "column": (slot_num - 1) % COLUMNS + 1,
                "class_id": class_id,
                "crop_path": str(out_path),
            })

    return rows, counts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recorta tableros 2×4 con OpenCV y organiza dataset/train y dataset/test."
    )
    parser.add_argument("--capturas", type=Path, default=DEFAULT_CAPTURAS,
                        help="Carpeta que contiene subcarpetas train/ y test/ con PNG+JSON.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Carpeta destino donde se creará train/, test/ y manifests/.")
    parser.add_argument("--zip", type=Path, default=None,
                        help="Opcional: ruta al ZIP descargado del generador (ej. ../capturas_2x4_epp.zip).")
    parser.add_argument("--manual", action="store_true",
                        help="Fuerza selección manual de 4 esquinas en cada tablero.")
    args = parser.parse_args()

    try:
        if args.zip is not None:
            extract_zip_if_given(args.zip, args.capturas)

        train_pairs = find_pairs(args.capturas / "train")
        test_pairs = find_pairs(args.capturas / "test")

        if not train_pairs or not test_pairs:
            raise FileNotFoundError(
                f"Se necesitan capturas PNG+JSON en '{args.capturas / 'train'}' y '{args.capturas / 'test'}'. "
                "Usa --zip ruta/al/capturas_2x4_epp.zip o descomprime el lote primero."
            )

        print(f"Tableros 2×4 encontrados -> train: {len(train_pairs)} | test: {len(test_pairs)}")
        all_rows: list[dict[str, Any]] = []

        for split, pairs in (("train", train_pairs), ("test", test_pairs)):
            rows, counts = process_split(split, pairs, args.dataset, args.manual)
            all_rows.extend(rows)
            summary = ", ".join(f"{cls}={counts[cls]}" for cls in sorted(VALID_CLASSES))
            print(f"  {split.upper()}: {len(rows)} recortes -> {summary}")

        manifest_path = args.dataset / "manifests" / "recortes.csv"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["split", "capture_id", "slot", "row", "column", "class_id", "crop_path"],
            )
            writer.writeheader()
            writer.writerows(all_rows)

        print(f"\nDataset listo en: {args.dataset.resolve()}")
        print(f"Manifiesto guardado en: {manifest_path.resolve()}")
        return 0
    except (FileNotFoundError, ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
