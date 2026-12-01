#!/usr/bin/env python3
"""Entrena y evalúa un clasificador HOG + SVM lineal sobre las 4 clases de EPP."""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from tablero_2x4 import prepare_hog_image, read_image

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT = BASE / "salida_ml"

# Ventana 64×64 con celdas 16×16 + suavizado + CLAHE (robusto ante moiré de fotos de celular)
HOG_WINDOW = (64, 64)
HOG_CELL = (16, 16)
HOG_BLOCK = (32, 32)
HOG_STRIDE = (16, 16)
BLUR_KSIZE = 5
USE_CLAHE = True
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

CLASS_NAMES_ES = {
    "bota": "Bota",
    "casco": "Casco",
    "chaleco": "Chaleco",
    "guante": "Guante",
}


def display_class(class_id: str) -> str:
    return CLASS_NAMES_ES.get(class_id, class_id)


def scan_dataset_folders(dataset_dir: Path) -> tuple[list[dict], list[str]]:
    """Lee imágenes desde dataset/train/<clase>/ y dataset/test/<clase>/."""
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"No se encontraron las carpetas 'train' y 'test' en {dataset_dir}. "
            "Ejecuta primero preparar_dataset.py."
        )

    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if len(classes) != 4:
        raise ValueError(
            f"Se esperaban exactamente 4 carpetas de clase en {train_dir}; se encontraron {len(classes)}: {classes}"
        )

    rows: list[dict] = []
    for split, split_dir in (("train", train_dir), ("test", test_dir)):
        for class_id in classes:
            class_dir = split_dir / class_id
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Falta la carpeta de clase '{class_id}' en {split_dir}")
            images = sorted(
                p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for img_path in images:
                rows.append({
                    "split": split,
                    "class_id": class_id,
                    "image_path": img_path.resolve(),
                })

    if not rows:
        raise ValueError("No se encontraron imágenes en el dataset.")
    return rows, classes


def augment_training_image(image: np.ndarray) -> list[np.ndarray]:
    """Genera variaciones geométricas únicamente para entrenamiento (volteo, giro, escala, traslación)."""
    variants: list[np.ndarray] = []
    h, w = image.shape[:2]
    for base in (image, cv2.flip(image, 1)):
        variants.append(base)
        for angle in (-16, -8, 8, 16):
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            variants.append(cv2.warpAffine(base, mat, (w, h), borderMode=cv2.BORDER_REPLICATE))
        for scale in (0.86, 1.12):
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
            variants.append(cv2.warpAffine(base, mat, (w, h), borderMode=cv2.BORDER_REPLICATE))
        for dx, dy in ((-12, 0), (12, 0), (0, -12), (0, 12)):
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            variants.append(cv2.warpAffine(base, mat, (w, h), borderMode=cv2.BORDER_REPLICATE))
    return variants


def extract_hog_from_split(
    rows: list[dict],
    hog: cv2.HOGDescriptor,
    label_to_index: dict[str, int],
    augment: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocesa imágenes con OpenCV (blur + CLAHE + escala de grises) y extrae HOG."""
    features = []
    targets = []
    for row in rows:
        image = read_image(row["image_path"])
        label_idx = label_to_index[row["class_id"]]
        images = augment_training_image(image) if augment else [image]
        for item in images:
            prepared = prepare_hog_image(item, HOG_WINDOW, BLUR_KSIZE, USE_CLAHE)
            descriptor = hog.compute(prepared)
            if descriptor is None:
                raise ValueError(f"No se pudo extraer HOG de: {row['image_path']}")
            features.append(descriptor.reshape(-1))
            targets.append(label_idx)
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.int32)


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    rows: list[dict],
    output: Path,
    split: str,
) -> dict:
    count = len(labels)
    matrix = np.zeros((count, count), dtype=int)
    for true, predicted in zip(y_true, y_pred):
        matrix[int(true), int(predicted)] += 1

    metrics = []
    f1_present = []
    weighted_f1 = 0.0
    for idx, label in enumerate(labels):
        tp = int(matrix[idx, idx])
        support = int(matrix[idx, :].sum())
        pred_count = int(matrix[:, idx].sum())
        precision = tp / pred_count if pred_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        metrics.append({
            "class_id": label,
            "support": support,
            "predicted_count": pred_count,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })
        if support:
            f1_present.append(f1)
            weighted_f1 += f1 * support

    matrix_file = output / f"matriz_confusion_{split}.csv"
    with matrix_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["real \\ predicha", *labels])
        for label, values in zip(labels, matrix):
            writer.writerow([label, *values.tolist()])

    metrics_file = output / f"metricas_por_clase_{split}.csv"
    with metrics_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    errors_file = output / f"errores_{split}.csv"
    with errors_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["archivo", "image_path", "real", "predicha"])
        writer.writeheader()
        for row, true, predicted in zip(rows, y_true, y_pred):
            if true != predicted:
                writer.writerow({
                    "archivo": row["image_path"].name,
                    "image_path": str(row["image_path"]),
                    "real": labels[int(true)],
                    "predicha": labels[int(predicted)],
                })

    total = len(y_true)
    correct = int(np.trace(matrix))
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(float(np.mean(f1_present)), 4) if f1_present else 0.0,
        "weighted_f1": round(weighted_f1 / total, 4) if total else 0.0,
        "correct": correct,
        "total": total,
        "per_class": metrics,
        "confusion_matrix": matrix.tolist(),
    }


def generate_html_report(output: Path, labels: list[str], test_eval: dict, counts: dict) -> Path:
    matrix = test_eval["confusion_matrix"]
    maximum = max((max(row) for row in matrix), default=1) or 1

    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    metric_rows = []
    for m in test_eval["per_class"]:
        metric_rows.append(
            f"<tr><td><strong>{html.escape(display_class(m['class_id']))}</strong></td>"
            f"<td>{m['support']}</td><td>{pct(m['precision'])}</td>"
            f"<td>{pct(m['recall'])}</td><td><strong>{pct(m['f1'])}</strong></td></tr>"
        )

    header = "".join(f"<th>{html.escape(display_class(lbl))}</th>" for lbl in labels)
    body = []
    for i, lbl in enumerate(labels):
        cells = []
        for j, val in enumerate(matrix[i]):
            alpha = 0.08 + 0.7 * (val / maximum)
            cells.append(f"<td style='background:rgba(27,94,67,{alpha:.2f});font-weight:700'>{val}</td>")
        body.append(f"<tr><th>{html.escape(display_class(lbl))}</th>{''.join(cells)}<td>{sum(matrix[i])}</td></tr>")

    errors_html = []
    errors_csv = output / "errores_test.csv"
    if errors_csv.is_file():
        with errors_csv.open(newline="", encoding="utf-8-sig") as f:
            for item in csv.DictReader(f):
                img_path = Path(item["image_path"])
                try:
                    rel = os.path.relpath(img_path, output).replace("\\", "/")
                except ValueError:
                    rel = ""
                img_tag = f"<img src='{html.escape(rel)}' alt='error'>" if rel and img_path.is_file() else ""
                errors_html.append(
                    f"<div class='err'>{img_tag}<div>{html.escape(display_class(item['real']))} → "
                    f"<b>{html.escape(display_class(item['predicha']))}</b></div>"
                    f"<small>{html.escape(item['archivo'])}</small></div>"
                )

    err_block = (
        f"<div class='err-grid'>{''.join(errors_html)}</div>"
        if errors_html else "<p>No se registraron errores en el conjunto de prueba.</p>"
    )

    doc = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<title>Evaluación HOG + SVM · EPP</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f4f7f5;color:#17241e;margin:0;padding:24px}}
main{{max-width:960px;margin:auto}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}}
.card,section{{background:#fff;border:1px solid #d6e0da;border-radius:12px;padding:16px}}
.card .v{{font-size:28px;font-weight:800;color:#1b5e43}}
section{{margin-top:16px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{border-bottom:1px solid #e1e9e4;padding:9px;text-align:center}}
th:first-child,td:first-child{{text-align:left}}
.err-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px}}
.err{{border:1px solid #d6e0da;border-radius:10px;padding:8px;text-align:center}}
.err img{{width:100%;height:120px;object-fit:contain;background:#f2f5f3}}
</style></head><body><main>
<h1>Evaluación HOG + SVM lineal (4 clases EPP)</h1>
<p>Train: {counts['train']} imágenes ({counts.get('train_augmented', counts['train'])} muestras con aumento) | Test: {counts['test']} imágenes</p>
<div class="cards">
  <div class="card"><div>Accuracy (test)</div><div class="v">{pct(test_eval['accuracy'])}</div></div>
  <div class="card"><div>Correctas</div><div class="v">{test_eval['correct']}/{test_eval['total']}</div></div>
  <div class="card"><div>F1 macro</div><div class="v">{pct(test_eval['macro_f1'])}</div></div>
  <div class="card"><div>Errores</div><div class="v">{test_eval['total'] - test_eval['correct']}</div></div>
</div>
<section><h2>Métricas por clase (test)</h2>
<table><thead><tr><th>Clase</th><th>Soporte</th><th>Precisión</th><th>Recall</th><th>F1</th></tr></thead>
<tbody>{''.join(metric_rows)}</tbody></table></section>
<section><h2>Matriz de confusión (Real ↓ / Predicha →)</h2>
<table><thead><tr><th>Real \\ Predicha</th>{header}<th>Total</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></section>
<section><h2>Errores observados en test</h2>{err_block}</section>
</main></body></html>"""

    report_path = output / "informe_evaluacion.html"
    report_path.write_text(doc, encoding="utf-8")
    (output / "index.html").write_text(doc, encoding="utf-8")
    return report_path


def print_distribution(rows: list[dict], labels: list[str]) -> None:
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        counts[row["split"]][row["class_id"]] += 1

    print("\nDistribución del dataset:")
    print(f"{'Clase':<14}{'Train':>8}{'Test':>8}{'Total':>8}")
    for label in labels:
        tr = counts["train"][label]
        te = counts["test"][label]
        print(f"{label:<14}{tr:>8}{te:>8}{tr + te:>8}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena HOG + SVM lineal con OpenCV.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--salida", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--c", type=float, default=1.0, help="Parámetro C del SVM lineal (defecto 1.0).")
    args = parser.parse_args()

    try:
        rows, labels = scan_dataset_folders(args.dataset)
        print_distribution(rows, labels)

        # Validar mínimo de la guía (4 train + 2 test por clase)
        counts_by_split = {
            split: Counter(r["class_id"] for r in rows if r["split"] == split)
            for split in ("train", "test")
        }
        for cls in labels:
            if counts_by_split["train"][cls] < 4:
                print(f"AVISO: '{cls}' tiene {counts_by_split['train'][cls]} imágenes en train (mínimo guía: 4).")
            if counts_by_split["test"][cls] < 2:
                print(f"AVISO: '{cls}' tiene {counts_by_split['test'][cls]} imágenes en test (mínimo guía: 2).")

        args.salida.mkdir(parents=True, exist_ok=True)
        hog = cv2.HOGDescriptor(HOG_WINDOW, HOG_BLOCK, HOG_STRIDE, HOG_CELL, 9)

        label_to_index = {label: idx for idx, label in enumerate(labels)}
        train_rows = [r for r in rows if r["split"] == "train"]
        test_rows = [r for r in rows if r["split"] == "test"]

        print("\nExtrayendo características HOG (blur + CLAHE + aumento de datos en train)...")
        x_train, y_train = extract_hog_from_split(train_rows, hog, label_to_index, augment=True)
        x_test, y_test = extract_hog_from_split(test_rows, hog, label_to_index, augment=False)

        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_LINEAR)
        svm.setC(float(args.c))
        svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 10000, 1e-6))

        print(f"Entrenando SVM lineal con {len(x_train)} muestras aumentadas (desde {len(train_rows)} originales)...")
        if not svm.train(x_train, cv2.ml.ROW_SAMPLE, y_train.reshape(-1, 1)):
            raise RuntimeError("OpenCV no pudo entrenar el clasificador SVM.")

        model_path = args.salida / "modelo_hog_svm.yml"
        svm.save(str(model_path))

        model_info = {
            "model": "HOG + SVM C-SVC lineal",
            "classes": labels,
            "label_to_index": label_to_index,
            "hog": {
                "window": list(HOG_WINDOW),
                "block": list(HOG_BLOCK),
                "stride": list(HOG_STRIDE),
                "cell": list(HOG_CELL),
                "orientation_bins": 9,
                "input": "escala de grises",
            },
            "preprocessing": {
                "blur_ksize": BLUR_KSIZE,
                "clahe": USE_CLAHE,
            },
            "svm": {"kernel": "LINEAR", "C": float(args.c)},
            "train_samples_augmented": int(len(x_train)),
        }
        (args.salida / "modelo_hog_svm.json").write_text(
            json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        _, test_pred = svm.predict(x_test)
        test_eval = evaluate(
            y_test,
            test_pred.reshape(-1).astype(int),
            labels,
            test_rows,
            args.salida,
            "test",
        )

        summary = {
            "counts": {"train": len(train_rows), "train_augmented": len(x_train), "test": len(test_rows)},
            "classes": labels,
            "test_evaluation": test_eval,
        }
        (args.salida / "resultados.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        report_path = generate_html_report(args.salida, labels, test_eval, summary["counts"])

        print(
            f"\nRESULTADOS TEST: {test_eval['correct']}/{test_eval['total']} correctos | "
            f"Accuracy = {test_eval['accuracy'] * 100:.1f}% | Macro-F1 = {test_eval['macro_f1'] * 100:.1f}%"
        )
        print("\nMatriz de confusión (Real ↓ / Predicha →):")
        print(f"{'Real \\ Pred':<14}" + "".join(f"{lbl:>10}" for lbl in labels))
        for lbl, row_vals in zip(labels, test_eval["confusion_matrix"]):
            print(f"{lbl:<14}" + "".join(f"{v:>10}" for v in row_vals))

        print("\nModelo guardado en:", model_path.resolve())
        print("Informe visual HTML:", report_path.resolve())
        return 0
    except (FileNotFoundError, ValueError, OSError, RuntimeError, cv2.error) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
