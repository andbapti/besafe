"""Funciones de dibujo (overlay) para la ventana de vista previa de besafe.

Se separan de `main.py` para que el bucle principal quede legible: aquí solo hay
primitivas de OpenCV (esqueleto, cajas, etiquetas y barra de estado).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from src.fall_detector import PersonPose
from src.spill_risk import LEVEL_HIGH, LEVEL_LOW, LEVEL_MEDIUM, DetectedObject
from src.textutil import to_ascii

# Paleta BGR (OpenCV usa el orden azul-verde-rojo)
COLOR_OK = (0, 200, 120)         # verde
COLOR_WARNING = (0, 170, 255)    # ámbar
COLOR_DANGER = (0, 40, 230)      # rojo
COLOR_NEUTRAL = (70, 70, 70)     # gris oscuro para fondos de etiqueta
COLOR_TEXT_LIGHT = (255, 255, 255)
COLOR_TEXT_DARK = (20, 20, 20)

# Color asociado a cada nivel de riesgo de derrame
RISK_COLORS = {
    LEVEL_LOW: COLOR_OK,
    LEVEL_MEDIUM: COLOR_WARNING,
    LEVEL_HIGH: COLOR_DANGER,
}

# Confianza mínima para dibujar un keypoint del esqueleto
VISIBLE_KEYPOINT_CONF = 0.4

# Conexiones del esqueleto COCO-17 (pares de índices de keypoint)
SKELETON_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),        # brazos y hombros
    (5, 11), (6, 12), (11, 12),                      # torso
    (11, 13), (13, 15), (12, 14), (14, 16),          # piernas
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),  # cabeza
)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_label_box(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    background: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = COLOR_TEXT_LIGHT,
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Dibuja un texto con rectángulo de fondo para que se lea sobre cualquier imagen.

    `origin` es (x, y) donde debe quedar la base del texto; la caja se dibuja justo
    encima de esa línea, como una etiqueta colgante. El texto se pasa a ASCII porque
    las fuentes de OpenCV no dibujan acentos ni símbolos.
    """
    text = to_ascii(text)
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, font_scale, thickness)
    frame_height, frame_width = frame.shape[:2]
    x, y = origin
    x = max(0, min(int(x), frame_width - text_w - 12))
    top = max(0, int(y) - text_h - 8)
    bottom = min(frame_height - 1, top + text_h + 10)
    cv2.rectangle(frame, (x, top), (x + text_w + 12, bottom), background, -1)
    cv2.putText(
        frame, text, (x + 6, bottom - 5), FONT, font_scale, text_color, thickness, cv2.LINE_AA
    )


def draw_skeleton(
    frame: np.ndarray,
    keypoints: np.ndarray,
    confidences: np.ndarray,
    color: Tuple[int, int, int],
) -> None:
    """Pinta las conexiones y puntos del esqueleto de una persona."""
    for start, end in SKELETON_EDGES:
        if confidences[start] < VISIBLE_KEYPOINT_CONF or confidences[end] < VISIBLE_KEYPOINT_CONF:
            continue
        point_a = (int(keypoints[start][0]), int(keypoints[start][1]))
        point_b = (int(keypoints[end][0]), int(keypoints[end][1]))
        cv2.line(frame, point_a, point_b, color, 2, cv2.LINE_AA)

    for index in range(len(keypoints)):
        if confidences[index] < VISIBLE_KEYPOINT_CONF:
            continue
        point = (int(keypoints[index][0]), int(keypoints[index][1]))
        cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)


def draw_person(
    frame: np.ndarray,
    pose: PersonPose,
    name: str,
    status: str,
    color: Tuple[int, int, int],
) -> None:
    """Pinta la caja y la etiqueta (nombre + estado) de una persona."""
    x1, y1, x2, y2 = pose.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{name} · {status}" if status else name
    draw_label_box(frame, label, (x1, y1 - 2), color, text_color=COLOR_TEXT_DARK if color == COLOR_WARNING else COLOR_TEXT_LIGHT)


def draw_object(frame: np.ndarray, obj: DetectedObject, color: Tuple[int, int, int]) -> None:
    """Pinta la máscara (contorno), la caja y la inclinación de un envase detectado."""
    if obj.mask is not None:
        contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, color, 1, cv2.LINE_AA)

    x1, y1, x2, y2 = obj.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    label = f"{obj.class_name} {obj.tilt_angle_deg:.0f}° · conf {obj.confidence:.2f}"
    draw_label_box(frame, label, (x1, y1 - 2), color, text_color=COLOR_TEXT_DARK if color == COLOR_WARNING else COLOR_TEXT_LIGHT)


def draw_scene_object(
    frame: np.ndarray,
    obj,
    color: Tuple[int, int, int] = COLOR_NEUTRAL,
) -> None:
    """Pinta un objeto común de la escena (caja fina y nombre con confianza)."""
    x1, y1, x2, y2 = obj.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    label = f"{obj.class_name} · {obj.confidence:.2f}"
    draw_label_box(frame, label, (x1, y1 - 2), color, COLOR_TEXT_LIGHT, font_scale=0.45)


def draw_hazard(frame: np.ndarray, hazard) -> None:
    """Pinta un riesgo general: caja gruesa del color de su nivel y motivo."""
    color = RISK_COLORS.get(hazard.risk_level, COLOR_OK)
    x1, y1, x2, y2 = hazard.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    label = f"{hazard.class_name} · {hazard.reason}"
    text_color = COLOR_TEXT_DARK if color == COLOR_WARNING else COLOR_TEXT_LIGHT
    draw_label_box(frame, label, (x1, y1 - 2), color, text_color, font_scale=0.5)


def draw_fire(frame: np.ndarray, bbox: Tuple[int, int, int, int], area_ratio: float) -> None:
    """Pinta la zona de fuego detectada (caja roja gruesa y porcentaje del encuadre)."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_DANGER, 3)
    draw_label_box(
        frame, f"FUEGO · {area_ratio * 100.0:.1f}% encuadre",
        (x1, y1 - 2), COLOR_DANGER, COLOR_TEXT_LIGHT, font_scale=0.55,
    )


def draw_aggression(
    frame: np.ndarray,
    attacker_bbox: Tuple[int, int, int, int],
    target_bbox: Tuple[int, int, int, int],
    strikes: int,
) -> None:
    """Pinta un episodio de agresión: cajas rojas y línea entre atacante y víctima."""
    for bbox, label in ((attacker_bbox, "AGRESIÓN"), (target_bbox, "VÍCTIMA")):
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_DANGER, 3)
        draw_label_box(frame, label, (x1, y1 - 2), COLOR_DANGER, COLOR_TEXT_LIGHT, font_scale=0.55)

    ax = (attacker_bbox[0] + attacker_bbox[2]) // 2
    ay = (attacker_bbox[1] + attacker_bbox[3]) // 2
    tx = (target_bbox[0] + target_bbox[2]) // 2
    ty = (target_bbox[1] + target_bbox[3]) // 2
    cv2.line(frame, (ax, ay), (tx, ty), COLOR_DANGER, 2, cv2.LINE_AA)
    draw_label_box(
        frame, f"{strikes} golpes", ((ax + tx) // 2, (ay + ty) // 2 - 4),
        COLOR_DANGER, COLOR_TEXT_LIGHT, font_scale=0.5,
    )


def draw_hud(
    frame: np.ndarray,
    fps: float,
    num_people: int,
    alert_text: Optional[str] = None,
) -> None:
    """Pinta la barra de estado (arriba a la izquierda) y la alerta activa (centrada)."""
    status = f"besafe · {fps:.1f} FPS · {num_people} persona(s)"
    draw_label_box(frame, status, (12, 40), COLOR_NEUTRAL, COLOR_TEXT_LIGHT, font_scale=0.6)

    if alert_text:
        alert_text = to_ascii(alert_text)
        (text_w, _), _ = cv2.getTextSize(alert_text, FONT, 0.8, 2)
        x = max(12, (frame.shape[1] - text_w) // 2)
        draw_label_box(
            frame, alert_text, (x, 96), COLOR_DANGER, COLOR_TEXT_LIGHT, font_scale=0.8, thickness=2
        )
