#!/usr/bin/env python3
"""Clasifica tableros 2×4 (por nombre específico o carpeta) y genera informes HTML secuenciales."""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tablero_2x4 import (
    CELL_HEIGHT,
    CELL_WIDTH,
    COLUMNS,
    TOTAL_SLOTS,
    extract_slots_from_board,
    is_empty_cell,
    prepare_hog_image,
    read_image,
    save_image,
)

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
DEFAULT_MODEL = BASE / "salida_ml" / "modelo_hog_svm.yml"
DEFAULT_META = BASE / "salida_ml" / "modelo_hog_svm.json"
CAPTURAS_DIR = PROJECT_ROOT / "capturas"
DEFAULT_EVAL_DIR = CAPTURAS_DIR / "evaluar"
DEFAULT_TEST_DIR = CAPTURAS_DIR / "test"
DEFAULT_TRAIN_DIR = CAPTURAS_DIR / "train"
DEFAULT_OUT_ROOT = BASE / "salida_prediccion"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

CLASS_NAMES_ES = {
    "bota": "Bota",
    "casco": "Casco",
    "chaleco": "Chaleco",
    "empty": "Vacío",
    "guante": "Guante",
}


def load_classifier(model_path: Path, metadata_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"No se encontró el modelo: {model_path}. Ejecuta entrenar_modelo.py primero.")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"No se encontró la metadata: {metadata_path}")

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    classes = sorted(meta["classes"])
    label_to_index = meta.get("label_to_index", {})
    if label_to_index:
        index_to_label = {int(idx): str(lbl) for lbl, idx in label_to_index.items()}
    else:
        index_to_label = {idx: str(lbl) for idx, lbl in enumerate(classes)}

    hog_cfg = meta.get("hog", {})
    window = tuple(hog_cfg.get("window", [64, 64]))
    block = tuple(hog_cfg.get("block", [32, 32]))
    stride = tuple(hog_cfg.get("stride", [16, 16]))
    cell = tuple(hog_cfg.get("cell", [16, 16]))
    bins = int(hog_cfg.get("orientation_bins", 9))

    prep_cfg = meta.get("preprocessing", {"blur_ksize": 0, "clahe": False})
    hog = cv2.HOGDescriptor(window, block, stride, cell, bins)
    svm = cv2.ml.SVM_load(str(model_path))
    if not svm.isTrained():
        raise ValueError("El archivo SVM no contiene un modelo entrenado.")
    return svm, hog, window, prep_cfg, index_to_label, classes


def predict_crop(
    crop: np.ndarray,
    svm,
    hog,
    window,
    prep_cfg: dict,
    index_to_label: dict[int, str],
    detect_empty: bool = True,
) -> str:
    if detect_empty and is_empty_cell(crop):
        return "empty"
    prepared = prepare_hog_image(
        crop,
        window=window,
        blur_ksize=int(prep_cfg.get("blur_ksize", 0)),
        use_clahe=bool(prep_cfg.get("clahe", False)),
    )
    descriptor = hog.compute(prepared)
    if descriptor is None:
        raise ValueError("No se pudo extraer HOG de la imagen.")
    sample = descriptor.reshape(1, -1).astype(np.float32)
    _, prediction = svm.predict(sample)
    pred_idx = int(round(float(prediction[0, 0])))
    return index_to_label[pred_idx]


def annotate_slot(image: np.ndarray, slot_num: int, class_id: str) -> None:
    idx = slot_num - 1
    row = idx // COLUMNS
    col = idx % COLUMNS
    x0 = col * CELL_WIDTH
    y0 = row * CELL_HEIGHT
    x1 = x0 + CELL_WIDTH
    y1 = y0 + CELL_HEIGHT

    color = (0, 145, 230) if class_id == "empty" else (35, 145, 75)
    cv2.rectangle(image, (x0 + 3, y0 + 3), (x1 - 4, y1 - 4), color, 3)
    text = f"{slot_num:02d} {CLASS_NAMES_ES.get(class_id, class_id)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, 0.55, 1)
    cv2.rectangle(image, (x0 + 8, y0 + 8), (min(x1 - 8, x0 + tw + 18), y0 + th + baseline + 16), (250, 250, 245), -1)
    cv2.putText(image, text, (x0 + 13, y0 + th + 12), font, 0.55, (20, 35, 25), 1, cv2.LINE_AA)


def resolve_board_by_name(query: str) -> tuple[Path, Path | None]:
    """Busca una imagen (y su JSON emparejado) por ruta o solo por nombre base."""
    raw_path = Path(query)
    if raw_path.is_file():
        img = raw_path.resolve()
        jp = img.with_suffix(".json")
        return img, (jp if jp.is_file() else None)

    search_dirs = [DEFAULT_EVAL_DIR, DEFAULT_TEST_DIR, DEFAULT_TRAIN_DIR, CAPTURAS_DIR]
    stem = raw_path.stem if raw_path.suffix else query
    has_ext = raw_path.suffix.lower() in IMAGE_EXTENSIONS

    found_img: Path | None = None
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        if has_ext:
            candidate = folder / raw_path.name
            if candidate.is_file():
                found_img = candidate.resolve()
                break
        else:
            for ext in IMAGE_EXTENSIONS:
                candidate = folder / f"{stem}{ext}"
                if candidate.is_file():
                    found_img = candidate.resolve()
                    break
            if found_img:
                break

    if not found_img:
        searched = ", ".join(str(d) for d in search_dirs)
        raise FileNotFoundError(
            f"No se encontró ninguna imagen llamada '{query}' en: {searched}"
        )

    # Recuperar JSON con el mismo nombre (en la misma carpeta o en las carpetas de capturas)
    json_path = found_img.with_suffix(".json")
    if not json_path.is_file():
        json_path = None
        for folder in search_dirs:
            cand = folder / f"{found_img.stem}.json"
            if cand.is_file():
                json_path = cand.resolve()
                break

    return found_img, json_path


def find_json_for_board(board_path: Path) -> Path | None:
    direct = board_path.with_suffix(".json")
    if direct.is_file():
        return direct.resolve()
    for folder in (DEFAULT_EVAL_DIR, DEFAULT_TEST_DIR, DEFAULT_TRAIN_DIR, CAPTURAS_DIR):
        cand = folder / f"{board_path.stem}.json"
        if cand.is_file():
            return cand.resolve()
    return None


def next_sequential_dir(root_dir: Path) -> Path:
    root_dir.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for child in root_dir.iterdir():
        if child.is_dir():
            m = re.match(r"^evaluacion_(\d+)$", child.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return root_dir / f"evaluacion_{max_num + 1:02d}"


def calculate_metrics(compared_rows: list[dict], class_labels: list[str]) -> dict:
    matrix = [[0 for _ in class_labels] for _ in class_labels]
    index = {lbl: idx for idx, lbl in enumerate(class_labels)}

    for r in compared_rows:
        matrix[index[r["real_class"]]][index[r["predicted_class"]]] += 1

    per_class = []
    f1_list = []
    weighted_f1 = 0.0
    for i, lbl in enumerate(class_labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        pred_cnt = sum(matrix[row][i] for row in range(len(class_labels)))
        prec = tp / pred_cnt if pred_cnt else 0.0
        rec = tp / support if support else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if support:
            f1_list.append(f1)
            weighted_f1 += f1 * support
        per_class.append({
            "class_id": lbl,
            "class_name": CLASS_NAMES_ES.get(lbl, lbl),
            "support": support,
            "predicted_count": pred_cnt,
            "precision": round(prec, 4),
            "recall": round(rec, 4) if support else None,
            "f1": round(f1, 4) if support else None,
        })

    total = len(compared_rows)
    correct = sum(matrix[i][i] for i in range(len(class_labels)))
    return {
        "total_positions": total,
        "correct": correct,
        "errors": total - correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1_list) / len(f1_list), 4) if f1_list else 0.0,
        "weighted_f1": round(weighted_f1 / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate_run_html_report(
    out_dir: Path,
    run_name: str,
    board_summaries: list[dict],
    class_labels: list[str],
    metrics: dict | None,
    all_rows: list[dict],
    compared_rows: list[dict],
) -> Path:
    board_cards = []
    for item in board_summaries:
        rel_img = html.escape(item["annotated_rel"], quote=True)
        cid = html.escape(item["capture_id"])
        display_labels = class_labels if "empty" in class_labels else [*class_labels, "empty"]
        counts_html = " · ".join(
            f"<b>{html.escape(CLASS_NAMES_ES.get(c, c))}:</b> {item['counts'].get(c, 0)}"
            for c in display_labels
        )
        alert_cls = "ok" if not item["missing"] else "warn"
        alert_txt = (
            "Cobertura completa (4/4 clases detectadas)"
            if not item["missing"]
            else f"Faltantes: {', '.join(item['missing'])}"
        )
        acc_line = (
            f"<div class='sub'>Exactitud contra JSON: <b>{item['hits']}/{item['valid_total']} "
            f"({item['acc'] * 100:.1f}%)</b></div>"
            if item["has_ref"]
            else "<div class='sub'>Sin JSON de referencia (solo predicción)</div>"
        )
        board_cards.append(
            f"<article class='board-card'>"
            f"<h3>{cid}</h3>"
            f"<a href='{rel_img}' target='_blank'><img src='{rel_img}' alt='{cid}'></a>"
            f"<p class='counts'>{counts_html}</p>"
            f"<div class='pill {alert_cls}'>{html.escape(alert_txt)}</div>"
            f"{acc_line}"
            f"</article>"
        )

    slot_table_rows = []
    for r in all_rows:
        real = r.get("real_class", "—")
        if real == "empty":
            status = "<span class='tag muted-tag'>Vacío en JSON</span>"
        elif real == "—":
            status = "<span class='tag muted-tag'>Sin referencia</span>"
        elif r.get("correct"):
            status = "<span class='tag ok'>✓ Acierto</span>"
        else:
            status = "<span class='tag warn'>✗ Error</span>"

        try:
            rel_crop = os.path.relpath(Path(r["crop_path"]), out_dir).replace("\\", "/")
        except ValueError:
            rel_crop = ""
        thumb = f"<img class='mini' src='{html.escape(rel_crop, quote=True)}' alt='recorte'>" if rel_crop else ""
        slot_table_rows.append(
            f"<tr>"
            f"<td>{thumb}</td>"
            f"<td>{html.escape(r['capture_id'])}</td>"
            f"<td>Casillero {r['slot']:02d} (F{r['row']}-C{r['column']})</td>"
            f"<td><strong>{html.escape(CLASS_NAMES_ES.get(r['predicted_class'], r['predicted_class']))}</strong></td>"
            f"<td>{html.escape(CLASS_NAMES_ES.get(real, real) if real not in ('—', 'empty') else real)}</td>"
            f"<td>{status}</td>"
            f"</tr>"
        )

    if metrics:
        cards_html = (
            f"<div class='card'><div class='label'>Accuracy</div><div class='value'>{pct(metrics['accuracy'])}</div>"
            f"<div class='sub'>{metrics['correct']} de {metrics['total_positions']} casilleros</div></div>"
            f"<div class='card'><div class='label'>F1 macro</div><div class='value'>{pct(metrics['macro_f1'])}</div><div class='sub'>Promedio por clase</div></div>"
            f"<div class='card'><div class='label'>Errores</div><div class='value'>{metrics['errors']}</div><div class='sub'>Posiciones confundidas</div></div>"
            f"<div class='card'><div class='label'>Tableros 2×4</div><div class='value'>{len(board_summaries)}</div><div class='sub'>Evaluados en esta corrida</div></div>"
        )
        metric_rows = "".join(
            f"<tr><td><strong>{html.escape(m['class_name'])}</strong></td><td>{m['support']}</td>"
            f"<td>{m['predicted_count']}</td><td>{pct(m['precision'])}</td>"
            f"<td>{pct(m['recall'])}</td><td>{pct(m['f1'])}</td></tr>"
            for m in metrics["per_class"]
        )
        matrix = metrics["confusion_matrix"]
        maximum = max((max(r) for r in matrix), default=1) or 1
        matrix_headers = "".join(f"<th>{html.escape(CLASS_NAMES_ES.get(lbl, lbl))}</th>" for lbl in class_labels)
        matrix_rows = []
        for i, lbl in enumerate(class_labels):
            cells = "".join(
                f"<td style='background:rgba(27,94,67,{0.08 + 0.7 * (v / maximum):.2f});font-weight:700'>{v}</td>"
                for v in matrix[i]
            )
            matrix_rows.append(
                f"<tr><th>{html.escape(CLASS_NAMES_ES.get(lbl, lbl))}</th>{cells}<td><b>{sum(matrix[i])}</b></td></tr>"
            )

        errors = [r for r in compared_rows if not r["correct"]]
        if errors:
            err_cards = []
            for r in errors:
                try:
                    rel_crop = os.path.relpath(Path(r["crop_path"]), out_dir).replace("\\", "/")
                except ValueError:
                    rel_crop = ""
                err_cards.append(
                    f"<div class='err'><img src='{html.escape(rel_crop, quote=True)}' alt='error'>"
                    f"<div><b>{html.escape(CLASS_NAMES_ES.get(r['real_class'], r['real_class']))}</b> → "
                    f"<b>{html.escape(CLASS_NAMES_ES.get(r['predicted_class'], r['predicted_class']))}</b></div>"
                    f"<small>{html.escape(r['capture_id'])} · casillero {r['slot']:02d}</small></div>"
                )
            err_block = f"<div class='err-grid'>{''.join(err_cards)}</div>"
        else:
            err_block = "<p>No se registraron errores contra las referencias JSON.</p>"

        eval_sections = f"""
        <section><h2>3. Rendimiento por categoría</h2>
        <table><thead><tr><th>Clase</th><th>Reales</th><th>Predichas</th><th>Precisión</th><th>Recall</th><th>F1</th></tr></thead>
        <tbody>{metric_rows}</tbody></table></section>
        <section><h2>4. Matriz de confusión (Real ↓ / Predicha →)</h2>
        <table><thead><tr><th>Real \\ Predicha</th>{matrix_headers}<th>Total</th></tr></thead>
        <tbody>{''.join(matrix_rows)}</tbody></table></section>
        <section><h2>5. Errores observados</h2>{err_block}</section>
        """
    else:
        cards_html = (
            f"<div class='card'><div class='label'>Tableros 2×4</div><div class='value'>{len(board_summaries)}</div><div class='sub'>Procesados</div></div>"
            f"<div class='card'><div class='label'>Casilleros clasificados</div><div class='value'>{len(all_rows)}</div><div class='sub'>Sin JSON de referencia</div></div>"
        )
        eval_sections = (
            "<section><h2>3. Evaluación contra referencia</h2>"
            "<p class='muted'>No se incluyó JSON para esta prueba; se muestra el detalle visual y conteo de negocio.</p></section>"
        )

    doc = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Informe · {html.escape(run_name)}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f4f7f5;color:#17241e;margin:0;padding:24px}}
main{{max-width:1140px;margin:auto}}
.eyebrow{{color:#1b5e43;font-size:12px;font-weight:800;letter-spacing:.1em;text-transform:uppercase}}
.top-links{{margin-bottom:10px;font-size:13px}}
.top-links a{{color:#1b5e43;font-weight:700;text-decoration:none}}
h1{{margin:4px 0 8px}}
.muted,.sub{{color:#5d6e65;font-size:13px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}}
.card,section{{background:#fff;border:1px solid #d6e0da;border-radius:12px;padding:18px}}
.card .label{{font-size:12px;font-weight:700;color:#5d6e65}}
.card .value{{font-size:30px;font-weight:800;color:#1b5e43;margin-top:4px}}
section{{margin-top:16px;overflow-x:auto}}
.board-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}}
.board-card{{border:1px solid #d6e0da;border-radius:10px;padding:12px;background:#fbfcfb}}
.board-card h3{{margin:0 0 8px;font-size:15px}}
.board-card img{{width:100%;border-radius:8px;display:block}}
.counts{{font-size:13px;margin:10px 0 6px}}
.pill,.tag{{display:inline-block;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:700}}
.ok{{background:#e6f2ec;color:#185139}}
.warn{{background:#fdf3e6;color:#8f4f0e}}
.muted-tag{{background:#eef2f0;color:#52615a}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{border-bottom:1px solid #e1e9e4;padding:8px 10px;text-align:center;vertical-align:middle}}
th:first-child,td:first-child{{text-align:left}}
.mini{{width:48px;height:48px;object-fit:contain;border-radius:6px;border:1px solid #dce5df;background:#f4f7f5}}
.err-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px}}
.err{{border:1px solid #d6e0da;border-radius:10px;padding:8px;text-align:center}}
.err img{{width:100%;height:120px;object-fit:contain;background:#f2f5f3}}
</style></head><body><main>
<div class="top-links"><a href="../index.html">← Volver al índice de evaluaciones</a></div>
<div class="eyebrow">Control EPP · Visión por computadora (HOG + SVM)</div>
<h1>Informe de predicción · {html.escape(run_name)}</h1>
<p class="muted">Generado el {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}</p>
<div class="cards">{cards_html}</div>
<section>
  <h2>1. Tablero(s) 2×4 clasificado(s) y lectura de negocio</h2>
  <div class="board-grid">{''.join(board_cards)}</div>
</section>
<section>
  <h2>2. Detalle casillero por casillero</h2>
  <table><thead><tr><th>Recorte</th><th>Captura</th><th>Posición</th><th>Predicción</th><th>Real (JSON)</th><th>Estado</th></tr></thead>
  <tbody>{''.join(slot_table_rows)}</tbody></table>
</section>
{eval_sections}
</main></body></html>"""

    index_path = out_dir / "index.html"
    index_path.write_text(doc, encoding="utf-8")
    (out_dir / "informe_evaluacion.html").write_text(doc, encoding="utf-8")
    return index_path


def update_master_index(out_root: Path) -> Path:
    """Genera salida_prediccion/index.html listando todas las evaluaciones secuenciales."""
    runs = []
    for child in sorted(out_root.iterdir(), reverse=True):
        if not child.is_dir():
            continue
        eval_json = child / "evaluacion.json"
        inv_json = child / "inventario_por_foto.json"
        if not (child / "index.html").is_file():
            continue
        meta = json.loads(eval_json.read_text(encoding="utf-8")) if eval_json.is_file() else {}
        inv = json.loads(inv_json.read_text(encoding="utf-8")) if inv_json.is_file() else {}
        runs.append({
            "name": child.name,
            "timestamp": meta.get("timestamp", inv.get("timestamp", "—")),
            "boards": inv.get("boards_count", "—"),
            "accuracy": pct(meta["accuracy"]) if "accuracy" in meta else "Sin JSON",
            "f1": pct(meta["macro_f1"]) if "macro_f1" in meta else "—",
            "errors": meta.get("errors", "—"),
            "targets": ", ".join(b["capture_id"] for b in inv.get("boards", [])),
        })

    rows_html = "".join(
        f"<tr>"
        f"<td><strong>{html.escape(r['name'])}</strong></td>"
        f"<td>{html.escape(str(r['targets']))}</td>"
        f"<td>{html.escape(str(r['boards']))}</td>"
        f"<td><strong>{html.escape(str(r['accuracy']))}</strong></td>"
        f"<td>{html.escape(str(r['f1']))}</td>"
        f"<td>{html.escape(str(r['errors']))}</td>"
        f"<td>{html.escape(str(r['timestamp']))}</td>"
        f"<td><a class='btn' href='{html.escape(r['name'])}/index.html'>Abrir informe →</a></td>"
        f"</tr>"
        for r in runs
    )

    doc = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Historial de Evaluaciones · EPP 2×4</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f4f7f5;color:#17241e;margin:0;padding:28px}}
main{{max-width:1060px;margin:auto;background:#fff;border:1px solid #d6e0da;border-radius:14px;padding:24px}}
.eyebrow{{color:#1b5e43;font-size:12px;font-weight:800;letter-spacing:.1em;text-transform:uppercase}}
h1{{margin:4px 0 8px}}
p{{color:#5d6e65}}
table{{width:100%;border-collapse:collapse;margin-top:16px;font-size:14px}}
th,td{{border-bottom:1px solid #e1e9e4;padding:10px;text-align:left}}
th{{background:#f4f8f5;font-size:12px;color:#4f6158}}
.btn{{display:inline-block;padding:6px 12px;background:#1b5e43;color:#fff;border-radius:8px;text-decoration:none;font-size:12px;font-weight:700}}
</style></head><body><main>
<div class="eyebrow">Control EPP · Historial de pruebas</div>
<h1>Evaluaciones ejecutadas (HOG + SVM)</h1>
<p>Cada ejecución genera una carpeta secuencial para conservar el historial de pruebas sin perder resultados anteriores.</p>
<table>
<thead><tr><th>Corrida</th><th>Captura(s)</th><th>Tableros</th><th>Accuracy</th><th>F1 macro</th><th>Errores</th><th>Fecha</th><th>Informe</th></tr></thead>
<tbody>{rows_html or '<tr><td colspan="8">Aún no hay evaluaciones registradas.</td></tr>'}</tbody>
</table>
</main></body></html>"""

    master = out_root / "index.html"
    master.write_text(doc, encoding="utf-8")
    return master


def process_boards(
    board_items: list[tuple[Path, Path | None]],
    manual: bool,
    out_dir: Path,
    svm,
    hog,
    window,
    prep_cfg: dict,
    index_to_label,
    classes: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "recortes_predichos"
    crops_dir.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    board_summaries = []
    inventory_boards = []

    print(f"FASE 1: Clasificando {len(board_items)} tablero(s) 2×4 (sin leer etiquetas JSON)...")
    for board_path, json_path in board_items:
        image = read_image(board_path)
        grid_meta = None
        if json_path and json_path.is_file():
            meta_raw = json.loads(json_path.read_text(encoding="utf-8-sig"))
            grid_meta = meta_raw.get("grid")

        crops, rectified = extract_slots_from_board(image, grid_meta=grid_meta, manual=manual)
        annotated = rectified.copy()

        counts = Counter()
        board_slots = []
        for slot_num in range(1, TOTAL_SLOTS + 1):
            crop = crops[slot_num - 1]
            pred = predict_crop(crop, svm, hog, window, prep_cfg, index_to_label, detect_empty=True)
            counts[pred] += 1
            annotate_slot(annotated, slot_num, pred)

            crop_path = crops_dir / f"{board_path.stem}_slot_{slot_num:02d}.png"
            save_image(crop_path, crop)
            row = {
                "capture_id": board_path.stem,
                "source_image": str(board_path),
                "slot": slot_num,
                "row": (slot_num - 1) // COLUMNS + 1,
                "column": (slot_num - 1) % COLUMNS + 1,
                "predicted_class": pred,
                "real_class": "—",
                "correct": "",
                "crop_path": str(crop_path),
            }
            board_slots.append(row)
            all_predictions.append(row)

        annotated_path = out_dir / f"{board_path.stem}_predicho.png"
        save_image(annotated_path, annotated)

        missing = [CLASS_NAMES_ES.get(c, c) for c in classes if counts[c] == 0]
        board_summaries.append({
            "capture_id": board_path.stem,
            "json_path": json_path,
            "annotated_rel": annotated_path.name,
            "counts": dict(counts),
            "missing": missing,
            "slots": board_slots,
            "has_ref": False,
            "hits": 0,
            "valid_total": 0,
            "acc": 0.0,
        })
        inventory_boards.append({
            "capture_id": board_path.stem,
            "annotated_image": annotated_path.name,
            "counts": dict(counts),
            "missing_classes": missing,
            "coverage": f"{len(classes) - len(missing)}/{len(classes)}",
        })

        print(
            f"  - {board_path.name}: "
            + ", ".join(f"{CLASS_NAMES_ES.get(c, c)}={counts[c]}" for c in [*classes, "empty"])
        )

    # FASE 2: Evaluación posterior con JSON (si existen, incluyendo vacíos)
    compared_rows = []
    for summary in board_summaries:
        jp = summary["json_path"]
        if not jp:
            continue
        ref_data = json.loads(jp.read_text(encoding="utf-8-sig"))
        ref_map = {int(s["slot"]): str(s["class_id"]) for s in ref_data.get("slots", [])}
        hits = 0
        valid_total = 0
        for row in summary["slots"]:
            real = ref_map.get(row["slot"], "empty")
            row["real_class"] = real
            valid_total += 1
            correct = row["predicted_class"] == real
            row["correct"] = correct
            if correct:
                hits += 1
            compared_rows.append(row)
        summary["has_ref"] = valid_total > 0
        summary["hits"] = hits
        summary["valid_total"] = valid_total
        summary["acc"] = (hits / valid_total) if valid_total else 0.0

    # Exportación completa de datos de la evaluación
    pred_fields = ["capture_id", "source_image", "slot", "row", "column", "real_class", "predicted_class", "correct", "crop_path"]
    write_csv(out_dir / "predicciones.csv", all_predictions, pred_fields)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "inventario_por_foto.json").write_text(
        json.dumps({"timestamp": timestamp, "boards_count": len(inventory_boards), "boards": inventory_boards},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    eval_labels = list(classes)
    if any(r["real_class"] == "empty" or r["predicted_class"] == "empty" for r in compared_rows):
        eval_labels.append("empty")

    metrics = calculate_metrics(compared_rows, eval_labels) if compared_rows else None
    if metrics:
        write_csv(
            out_dir / "metricas_por_clase.csv",
            metrics["per_class"],
            ["class_id", "class_name", "support", "predicted_count", "precision", "recall", "f1"],
        )
        matrix_rows = [
            {"real_class": lbl, **{f"pred_{p}": val for p, val in zip(eval_labels, vals)}}
            for lbl, vals in zip(eval_labels, metrics["confusion_matrix"])
        ]
        write_csv(out_dir / "matriz_confusion.csv", matrix_rows, ["real_class", *[f"pred_{c}" for c in eval_labels]])
        errors = [r for r in compared_rows if not r["correct"]]
        write_csv(out_dir / "errores.csv", errors, pred_fields)
        (out_dir / "evaluacion.json").write_text(
            json.dumps({"timestamp": timestamp, **metrics}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    report_path = generate_run_html_report(
        out_dir, out_dir.name, board_summaries, eval_labels, metrics, all_rows=all_predictions, compared_rows=compared_rows
    )

    print("\nResultados guardados en:", out_dir.resolve())
    if metrics:
        print(f"  Exactitud contra JSON: {metrics['correct']}/{metrics['total_positions']} ({pct(metrics['accuracy'])}) | F1 macro: {pct(metrics['macro_f1'])}")
    print(f"  Informe de esta prueba: {report_path.resolve()}")


def run_individual_prediction(target_path: Path, svm, hog, window, prep_cfg: dict, index_to_label) -> None:
    if target_path.is_file():
        files = [target_path]
    elif target_path.is_dir():
        files = sorted(p for p in target_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        raise FileNotFoundError(f"No existe la ruta: {target_path}")

    if not files:
        raise ValueError(f"No se encontraron imágenes en: {target_path}")

    print(f"\nPredicción sobre {len(files)} imagen(es) individual(es):")
    counts = Counter()
    for img_path in files:
        crop = read_image(img_path)
        pred = predict_crop(crop, svm, hog, window, prep_cfg, index_to_label, detect_empty=True)
        counts[pred] += 1
        print(f"  {img_path.name:<32} -> {CLASS_NAMES_ES.get(pred, pred)} ({pred})")
    print("\nConteo total predicho:", dict(counts))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Predice tableros 2×4 por nombre específico o carpeta y genera informes HTML secuenciales."
    )
    parser.add_argument("objetivo", nargs="?", default=None,
                        help="Opcional: nombre de archivo (ej. captura_test_01) o ruta a imagen.")
    parser.add_argument("--nombre", "--tablero", dest="tablero", type=str, default=None,
                        help="Nombre o ruta de un tablero específico (ej. captura_test_01).")
    parser.add_argument("--entrada", type=Path, default=None,
                        help="Carpeta con fotos 2×4 (defecto: ../capturas/evaluar o ../capturas/test).")
    parser.add_argument("--individual", type=Path, default=None,
                        help="Imagen suelta o carpeta de recortes individuales.")
    parser.add_argument("--manual", action="store_true", help="Fuerza selección manual de 4 esquinas.")
    parser.add_argument("--modelo", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--salida", type=Path, default=None,
                        help="Carpeta específica de salida. Si se omite, crea evaluacion_01, evaluacion_02, etc.")
    parser.add_argument("--sobrescribir", action="store_true",
                        help="Si se indica junto con --salida, reemplaza esa carpeta antes de escribir.")
    args = parser.parse_args()

    try:
        svm, hog, window, prep_cfg, index_to_label, classes = load_classifier(args.modelo, args.meta)

        if args.individual is not None:
            run_individual_prediction(args.individual, svm, hog, window, prep_cfg, index_to_label)
            return 0

        target_name = args.tablero or args.objetivo
        if target_name is not None:
            img_path, json_path = resolve_board_by_name(target_name)
            print(f"Archivo encontrado: {img_path.name} | JSON: {json_path.name if json_path else 'No encontrado (solo predicción)'}")
            board_items = [(img_path, json_path)]
        else:
            if args.entrada is not None:
                input_dir = args.entrada
            else:
                eval_imgs = sorted(
                    p for p in DEFAULT_EVAL_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ) if DEFAULT_EVAL_DIR.is_dir() else []
                input_dir = DEFAULT_EVAL_DIR if eval_imgs else DEFAULT_TEST_DIR

            if not input_dir.is_dir():
                raise FileNotFoundError(f"No existe la carpeta de entrada: {input_dir}")

            boards = sorted(
                p for p in input_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not boards:
                raise ValueError(f"No se encontraron imágenes en {input_dir}")
            board_items = [(b, find_json_for_board(b)) for b in boards]

        if args.salida is not None:
            out_dir = args.salida if args.salida.is_absolute() else (BASE / args.salida).resolve()
            if out_dir.exists() and any(out_dir.iterdir()):
                if not args.sobrescribir:
                    raise FileExistsError(f"La carpeta ya existe: {out_dir}. Usa --sobrescribir o quita --salida para modo secuencial.")
                if BASE not in out_dir.parents:
                    raise ValueError("Por seguridad, --sobrescribir solo opera dentro de cv-lab/.")
                shutil.rmtree(out_dir)
        else:
            out_dir = next_sequential_dir(DEFAULT_OUT_ROOT)

        process_boards(board_items, args.manual, out_dir, svm, hog, window, prep_cfg, index_to_label, classes)

        if out_dir.parent == DEFAULT_OUT_ROOT:
            master = update_master_index(DEFAULT_OUT_ROOT)
            print(f"  Índice general de pruebas: {master.resolve()}")

        return 0
    except (FileNotFoundError, FileExistsError, ValueError, OSError, RuntimeError, cv2.error) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
