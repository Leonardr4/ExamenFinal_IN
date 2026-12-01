#!/usr/bin/env python3
"""Utilidades OpenCV para lectura, rectificación y recorte de la matriz 2×4 de EPP."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

ROWS = 2
COLUMNS = 4
TOTAL_SLOTS = ROWS * COLUMNS
CELL_WIDTH = 210
CELL_HEIGHT = 210
WARP_WIDTH = COLUMNS * CELL_WIDTH
WARP_HEIGHT = ROWS * CELL_HEIGHT

# Dimensiones exactas exportadas por el generador 2x4
EXPECTED_BOARD_WIDTH = 960
EXPECTED_BOARD_HEIGHT = 520
EXPECTED_START_X = 36
EXPECTED_START_Y = 36
EXPECTED_GAP = 16


@dataclass
class CornerPicker:
    scale: float
    points: list[tuple[int, int]]

    def callback(self, event: int, x: int, y: int, flags: int, userdata: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((int(round(x / self.scale)), int(round(y / self.scale))))


def read_image(path: Path) -> np.ndarray:
    """Lee una imagen soportando rutas en Windows con espacios o tildes."""
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {path}")
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"No se pudo decodificar la imagen con OpenCV: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    """Guarda una imagen PNG/JPG soportando rutas en Windows con caracteres especiales."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"No se pudo codificar la imagen: {path}")
    encoded.tofile(str(path))


def order_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Ordena 4 esquinas en: superior izq., superior der., inferior der., inferior izq."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("Se necesitan exactamente cuatro puntos (esquinas).")
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]
    ordered[2] = pts[np.argmax(sums)]
    ordered[1] = pts[np.argmin(diffs)]
    ordered[3] = pts[np.argmax(diffs)]
    return ordered


def select_corners(image: np.ndarray) -> np.ndarray:
    """Permite seleccionar manualmente las 4 esquinas exteriores de la matriz 2×4."""
    height, width = image.shape[:2]
    scale = min(1.0, 1200 / width, 760 / height)
    preview = cv2.resize(image, (int(width * scale), int(height * scale)))
    picker = CornerPicker(scale=scale, points=[])
    window = "Seleccionar matriz 2x4 - 4 esquinas"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, picker.callback)

    instructions = [
        "Haz clic en las 4 esquinas EXTERIORES de la matriz 2x4:",
        "1. sup. izq   2. sup. der   3. inf. der   4. inf. izq",
        "ENTER: confirmar | R: reiniciar | ESC: cancelar",
    ]

    while True:
        canvas = preview.copy()
        for index, (x, y) in enumerate(picker.points):
            px, py = int(round(x * scale)), int(round(y * scale))
            cv2.circle(canvas, (px, py), 8, (0, 255, 255), -1)
            cv2.putText(canvas, str(index + 1), (px + 9, py - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, str(index + 1), (px + 9, py - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        y0 = 26
        for line in instructions:
            cv2.putText(canvas, line, (12, y0), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, line, (12, y0), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (255, 255, 255), 1, cv2.LINE_AA)
            y0 += 24
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (10, 13) and len(picker.points) == 4:
            break
        if key in (ord("r"), ord("R")):
            picker.points.clear()
        if key == 27:
            cv2.destroyWindow(window)
            raise RuntimeError("Selección cancelada por el usuario.")

    cv2.destroyWindow(window)
    return order_corners(picker.points)


def rectify_board(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Aplica transformación de perspectiva sobre las 4 esquinas de la matriz 2×4."""
    destination = np.float32([
        [0, 0],
        [WARP_WIDTH - 1, 0],
        [WARP_WIDTH - 1, WARP_HEIGHT - 1],
        [0, WARP_HEIGHT - 1],
    ])
    matrix = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(image, matrix, (WARP_WIDTH, WARP_HEIGHT), flags=cv2.INTER_CUBIC)


def extract_slots_from_board(
    image: np.ndarray,
    grid_meta: dict[str, Any] | None = None,
    manual: bool = False,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Extrae los 8 recortes (2×4) y devuelve (lista_de_recortes, tablero_rectificado).

    Si la imagen proviene del generador (960×520 o coincide con `grid_meta`) y `manual=False`,
    recorta directamente las 8 celdas sin pedir clics. Si es una foto externa o `manual=True`,
    solicita las 4 esquinas para rectificar la perspectiva.
    """
    height, width = image.shape[:2]

    if not manual and grid_meta:
        expected_w = int(grid_meta.get("image_width", EXPECTED_BOARD_WIDTH))
        expected_h = int(grid_meta.get("image_height", EXPECTED_BOARD_HEIGHT))
        if (width, height) == (expected_w, expected_h):
            start_x = int(grid_meta.get("start_x", EXPECTED_START_X))
            start_y = int(grid_meta.get("start_y", EXPECTED_START_Y))
            cell_w = int(grid_meta.get("cell_width", CELL_WIDTH))
            cell_h = int(grid_meta.get("cell_height", CELL_HEIGHT))
            gap = int(grid_meta.get("gap", EXPECTED_GAP))
            return _crop_with_offsets(image, start_x, start_y, cell_w, cell_h, gap)

    if not manual and (width, height) == (EXPECTED_BOARD_WIDTH, EXPECTED_BOARD_HEIGHT):
        return _crop_with_offsets(
            image, EXPECTED_START_X, EXPECTED_START_Y, CELL_WIDTH, CELL_HEIGHT, EXPECTED_GAP
        )

    corners = select_corners(image)
    rectified = rectify_board(image, corners)
    # Recorta un ligero margen interno (4%) para evitar bordes oscuros de la grilla en fotos de celular
    margin_x = int(CELL_WIDTH * 0.04)
    margin_y = int(CELL_HEIGHT * 0.04)
    crops: list[np.ndarray] = []
    for slot_index in range(TOTAL_SLOTS):
        row = slot_index // COLUMNS
        col = slot_index % COLUMNS
        x0 = col * CELL_WIDTH + margin_x
        x1 = (col + 1) * CELL_WIDTH - margin_x
        y0 = row * CELL_HEIGHT + margin_y
        y1 = (row + 1) * CELL_HEIGHT - margin_y
        crop = rectified[y0:y1, x0:x1]
        if crop.size == 0:
            raise ValueError(f"Recorte vacío en casillero {slot_index + 1}.")
        crops.append(cv2.resize(crop, (CELL_WIDTH, CELL_HEIGHT), interpolation=cv2.INTER_AREA))
    return crops, rectified


def _crop_with_offsets(
    image: np.ndarray,
    start_x: int,
    start_y: int,
    cell_w: int,
    cell_h: int,
    gap: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    crops: list[np.ndarray] = []
    rectified = np.zeros((WARP_HEIGHT, WARP_WIDTH, 3), dtype=image.dtype)

    for slot_index in range(TOTAL_SLOTS):
        row = slot_index // COLUMNS
        col = slot_index % COLUMNS
        sx = start_x + col * (cell_w + gap)
        sy = start_y + row * (cell_h + gap)
        crop = image[sy : sy + cell_h, sx : sx + cell_w]
        if crop.size == 0:
            raise ValueError(f"No se pudo recortar el casillero {slot_index + 1}.")
        if (crop.shape[1], crop.shape[0]) != (CELL_WIDTH, CELL_HEIGHT):
            crop = cv2.resize(crop, (CELL_WIDTH, CELL_HEIGHT), interpolation=cv2.INTER_AREA)
        crops.append(crop)

        dx = col * CELL_WIDTH
        dy = row * CELL_HEIGHT
        rectified[dy : dy + CELL_HEIGHT, dx : dx + CELL_WIDTH] = crop

    return crops, rectified


def parse_points(raw: str) -> np.ndarray:
    """Convierte 'x,y;x,y;x,y;x,y' a 4 esquinas ordenadas."""
    try:
        points = [[float(axis) for axis in point.split(",")] for point in raw.split(";")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Formato esperado: x,y;x,y;x,y;x,y") from exc
    if len(points) != 4 or any(len(point) != 2 for point in points):
        raise argparse.ArgumentTypeError("Se deben indicar cuatro pares x,y.")
    return order_corners(points)


def prepare_hog_image(
    image: np.ndarray,
    window: tuple[int, int] = (64, 64),
    blur_ksize: int = 5,
    use_clahe: bool = True,
) -> np.ndarray:
    """Preprocesa un recorte para HOG reduciendo moiré de pantalla e iluminación irregular."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if blur_ksize and blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)
    return cv2.resize(gray, window, interpolation=cv2.INTER_AREA)


def is_empty_cell(
    image: np.ndarray,
    edge_thresh: float = 0.008,
    contrast_thresh: float = 65.0,
) -> bool:
    """Detecta con OpenCV si el centro de un casillero está vacío antes de usar el SVM."""
    h, w = image.shape[:2]
    center = image[int(h * 0.14) : int(h * 0.86), int(w * 0.14) : int(w * 0.86)]
    if center.size == 0:
        return False
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY) if center.ndim == 3 else center
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edge_ratio = float(np.mean(edges > 0))
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    return edge_ratio < edge_thresh and contrast < contrast_thresh
