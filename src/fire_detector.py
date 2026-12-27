"""Detección de fuego (llama) por color, constancia y parpadeo.

No usa red neuronal: busca en la imagen los píxeles del rango de color del fuego
(naranja-amarillo muy saturado y brillante) sobre una imagen reducida, agrupa los
contornos y decide con lógica temporal:

* El área de llamas debe superar `min_area_ratio` del encuadre.
* Debe mantenerse `sustain_seconds` (llama constante, no un reflejo puntual).
* El área debe oscilar (parpadeo) por encima de `flicker_min`: una luz fija o una
  superficie naranja estática no parpadea, una llama sí.

Cuando lo confirma, emite un `FireEvent` (que main convierte en alerta).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

# Ancho al que se reduce la imagen para analizar el color (velocidad)
ANALYSIS_WIDTH = 480

# Rango de color del fuego en HSV (OpenCV: H 0..179, S y V 0..255).
# Umbrales altos a propósito: solo píxeles muy saturados y casi blancos de brillo;
# así no confundimos piel, madera o una lámpara cálida con una llama.
HUE_MAX = 25             # naranja-amarillo
HUE_WRAP_MIN = 172       # rojo intenso (cerca de 180)
SAT_MIN = 120            # llama muy saturada
VAL_MIN = 235            # llama muy brillante


@dataclass
class FireState:
    """Estado del análisis de fuego en este frame."""

    detected: bool
    bbox: Optional[Tuple[int, int, int, int]]
    area_ratio: float                      # área de llamas / área del encuadre
    flicker: float                         # variación relativa del área (0..1+)


@dataclass
class FireEvent:
    """Fuego confirmado: llama constante y con parpadeo."""

    bbox: Tuple[int, int, int, int]
    area_ratio: float
    flicker: float


class FireDetector:
    """Busca llamas por color en la imagen y confirma si son constantes."""

    def __init__(
        self,
        min_area_ratio: float = 0.004,
        sustain_seconds: float = 1.5,
        flicker_min: float = 0.15,
        shape_change_min: float = 0.15,
        window_seconds: float = 2.0,
        min_samples: int = 4,
    ) -> None:
        self.min_area_ratio = float(min_area_ratio)
        self.sustain_seconds = float(sustain_seconds)
        self.flicker_min = float(flicker_min)
        self.shape_change_min = float(shape_change_min)
        self.window_seconds = float(window_seconds)
        self.min_samples = int(min_samples)

        # Historial de (tiempo, área_relativa) para medir constancia y parpadeo
        self._samples: Deque[Tuple[float, float]] = deque()
        # Cambio de forma entre muestras consecutivas (0 = la mancha no se mueve)
        self._shape_changes: Deque[float] = deque()
        self._previous_mask: Optional[np.ndarray] = None
        self._since: Optional[float] = None
        self._alerted = False

    @classmethod
    def from_config(cls, cfg: dict) -> "FireDetector":
        """Construye el detector con los valores de config.yaml."""
        fire_cfg = cfg.get("fire", {}) or {}
        return cls(
            min_area_ratio=float(fire_cfg.get("min_area_ratio", 0.004)),
            sustain_seconds=float(fire_cfg.get("sustain_seconds", 1.5)),
            flicker_min=float(fire_cfg.get("flicker_min", 0.15)),
            shape_change_min=float(fire_cfg.get("shape_change_min", 0.15)),
            window_seconds=float(fire_cfg.get("window_seconds", 2.0)),
            min_samples=int(fire_cfg.get("min_samples", 4)),
        )

    # ------------------------------------------------------------------ API

    def process(self, frame: np.ndarray, now: Optional[float] = None) -> Tuple[FireState, Optional[FireEvent]]:
        """Analiza el frame y devuelve (estado, evento confirmado o None)."""
        timestamp = time.monotonic() if now is None else now

        scale = ANALYSIS_WIDTH / float(frame.shape[1])
        small = cv2.resize(frame, (ANALYSIS_WIDTH, max(1, int(frame.shape[0] * scale))))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        lower_a = np.array([0, SAT_MIN, VAL_MIN], dtype=np.uint8)
        upper_a = np.array([HUE_MAX, 255, 255], dtype=np.uint8)
        lower_b = np.array([HUE_WRAP_MIN, SAT_MIN, VAL_MIN], dtype=np.uint8)
        upper_b = np.array([179, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_a, upper_a) | cv2.inRange(hsv, lower_b, upper_b)

        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        total = float(small.shape[0] * small.shape[1])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = [c for c in contours if cv2.contourArea(c) >= self.min_area_ratio * total]

        if not big:
            self._samples.clear()
            self._shape_changes.clear()
            self._previous_mask = None
            self._since = None
            self._alerted = False
            return FireState(False, None, 0.0, 0.0), None

        largest = max(big, key=cv2.contourArea)
        area_ratio = float(cv2.contourArea(largest) / total)
        x, y, w, h = cv2.boundingRect(largest)
        bbox = (
            int(x / scale), int(y / scale),
            int((x + w) / scale), int((y + h) / scale),
        )

        self._samples.append((timestamp, area_ratio))
        while self._samples and timestamp - self._samples[0][0] > self.window_seconds:
            self._samples.popleft()
        flicker = self._flicker()
        shape_change = self._shape_change(mask)
        self._shape_changes.append(shape_change)
        if len(self._shape_changes) > 60:
            self._shape_changes.popleft()
        mean_shape_change = sum(self._shape_changes) / len(self._shape_changes)

        if self._since is None:
            self._since = timestamp
            self._alerted = False
        elapsed = timestamp - self._since

        event: Optional[FireEvent] = None
        if (
            not self._alerted
            and elapsed >= self.sustain_seconds
            and len(self._samples) >= self.min_samples
            and flicker >= self.flicker_min
            and mean_shape_change >= self.shape_change_min
        ):
            self._alerted = True
            event = FireEvent(bbox=bbox, area_ratio=area_ratio, flicker=flicker)

        return FireState(True, bbox, area_ratio, flicker), event

    def _shape_change(self, mask: np.ndarray) -> float:
        """Cuánto cambia la mancha respecto a la muestra anterior (1 - IoU, 0 = igual)."""
        previous = self._previous_mask
        self._previous_mask = mask
        if previous is None:
            return 0.0
        union = np.count_nonzero((mask > 0) | (previous > 0))
        if union == 0:
            return 0.0
        intersection = np.count_nonzero((mask > 0) & (previous > 0))
        return 1.0 - (intersection / union)

    def _flicker(self) -> float:
        """Variación relativa del área de llamas en la ventana reciente (0 = fija)."""
        if len(self._samples) < 2:
            return 0.0
        areas = [a for _, a in self._samples]
        mean = sum(areas) / len(areas)
        if mean <= 1e-9:
            return 0.0
        return (max(areas) - min(areas)) / mean
