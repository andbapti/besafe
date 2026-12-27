"""Detección de agresión entre personas a partir de la pose (golpes repetidos).

La idea es "lógica con constancia", para no confundir un gesto o un juego con una agresión:

* Un **golpe** es una muñeca que se mueve muy rápido (`strike_speed`, en alturas de
  pantalla por segundo) y termina junto a la cabeza o el pecho de **otra** persona
  (a `strike_distance_ratio` de la altura).
* Un golpe aislado **no** es agresión.
* Si la **misma** persona lanza al menos `min_strikes` golpes a la **misma** persona
  dentro de `window_seconds`, se confirma la agresión y se emite un `AggressionEvent`.
* Tras avisar, no se repite mientras el episodio siga; si la ventana se queda sin
  golpes, el episodio se cierra y se podrá volver a avisar.

Todo con keypoints (no hace falta otra red): muñecas 9/10, nariz 0, hombros 5/6.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.fall_detector import LEFT_WRIST, RIGHT_WRIST, PersonPose

# Keypoint de la nariz y hombros (para calcular la zona de impacto)
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6

# Vínculo (atacante, víctima)
Pair = Tuple[int, int]


@dataclass
class AggressionEvent:
    """Agresión confirmada: varios golpes de una persona hacia otra en poco tiempo."""

    attacker_id: int
    target_id: int
    strikes: int
    window_seconds: float
    attacker_bbox: Tuple[int, int, int, int]
    target_bbox: Tuple[int, int, int, int]


@dataclass
class AggressionResult:
    """Resultado de un ciclo de análisis de agresión."""

    events: List[AggressionEvent] = field(default_factory=list)
    active: List[Tuple[int, int, int]] = field(default_factory=list)  # (atacante, víctima, golpes)


class AggressionDetector:
    """Detecta golpes repetidos entre personas usando los keypoints de la pose."""

    def __init__(
        self,
        strike_speed: float = 2.0,
        strike_distance_ratio: float = 0.15,
        window_seconds: float = 4.0,
        min_strikes: int = 3,
        strike_cooldown_seconds: float = 0.5,
        min_keypoint_conf: float = 0.35,
    ) -> None:
        self.strike_speed = float(strike_speed)
        self.strike_distance_ratio = float(strike_distance_ratio)
        self.window_seconds = float(window_seconds)
        self.min_strikes = int(min_strikes)
        self.strike_cooldown_seconds = float(strike_cooldown_seconds)
        self.min_keypoint_conf = float(min_keypoint_conf)

        # Última posición de cada muñeca por persona: {track: {wrist_idx: (t, x, y)}}
        self._wrist_prev: Dict[int, Dict[int, Tuple[float, float, float]]] = {}
        # Instantes de golpe por (atacante, víctima)
        self._strikes: Dict[Pair, Deque[float]] = {}
        # Episodios ya avisados
        self._alerted: Dict[Pair, bool] = {}

    @classmethod
    def from_config(cls, cfg: dict) -> "AggressionDetector":
        """Construye el detector con los valores de config.yaml."""
        agg_cfg = cfg.get("aggression", {}) or {}
        return cls(
            strike_speed=float(agg_cfg.get("strike_speed", 2.0)),
            strike_distance_ratio=float(agg_cfg.get("strike_distance_ratio", 0.15)),
            window_seconds=float(agg_cfg.get("window_seconds", 4.0)),
            min_strikes=int(agg_cfg.get("min_strikes", 3)),
            strike_cooldown_seconds=float(agg_cfg.get("strike_cooldown_seconds", 0.5)),
            min_keypoint_conf=float(agg_cfg.get("min_keypoint_conf", 0.35)),
        )

    # ------------------------------------------------------------------ API

    def process(
        self,
        poses: Sequence[PersonPose],
        frame_shape: Tuple[int, ...],
        now: Optional[float] = None,
    ) -> AggressionResult:
        """Analiza las poses del frame y actualiza el conteo de golpes por pareja."""
        timestamp = time.monotonic() if now is None else now
        frame_height = float(frame_shape[0])

        result = AggressionResult()
        seen_ids = set()

        for pose in poses:
            seen_ids.add(pose.track_id)
            prev = self._wrist_prev.get(pose.track_id, {})
            current: Dict[int, Tuple[float, float, float]] = {}

            for wrist_idx in (LEFT_WRIST, RIGHT_WRIST):
                if pose.keypoint_conf[wrist_idx] < self.min_keypoint_conf:
                    continue
                x, y = float(pose.keypoints[wrist_idx][0]), float(pose.keypoints[wrist_idx][1])
                current[wrist_idx] = (timestamp, x, y)

                previous = prev.get(wrist_idx)
                if previous is None:
                    continue
                dt = timestamp - previous[0]
                if dt <= 1e-3 or dt > 0.6:
                    continue
                moved = math.hypot(x - previous[1], y - previous[2])
                speed = moved / dt / frame_height
                if speed < self.strike_speed:
                    continue

                # ¿El golpe termina junto a la cabeza/pecho de otra persona?
                for other in poses:
                    if other.track_id == pose.track_id:
                        continue
                    target_point = self._impact_point(other)
                    if target_point is None:
                        continue
                    distance = math.hypot(x - target_point[0], y - target_point[1])
                    if distance / frame_height <= self.strike_distance_ratio:
                        self._register_strike(pose.track_id, other.track_id, timestamp)
                        break

            self._wrist_prev[pose.track_id] = current

        # Personas que ya no están: olvidar sus muñecas
        for track_id in list(self._wrist_prev):
            if track_id not in seen_ids:
                self._wrist_prev.pop(track_id, None)

        self._refresh(timestamp, poses, result)
        return result

    # ------------------------------------------------------------- internals

    def _impact_point(self, pose: PersonPose) -> Optional[Tuple[float, float]]:
        """Punto de impacto de una persona: nariz si se ve, si no, centro de hombros."""
        if pose.keypoint_conf[NOSE] >= self.min_keypoint_conf:
            return float(pose.keypoints[NOSE][0]), float(pose.keypoints[NOSE][1])
        left_ok = pose.keypoint_conf[LEFT_SHOULDER] >= self.min_keypoint_conf
        right_ok = pose.keypoint_conf[RIGHT_SHOULDER] >= self.min_keypoint_conf
        if left_ok and right_ok:
            xs = (pose.keypoints[LEFT_SHOULDER][0] + pose.keypoints[RIGHT_SHOULDER][0]) / 2.0
            ys = (pose.keypoints[LEFT_SHOULDER][1] + pose.keypoints[RIGHT_SHOULDER][1]) / 2.0
            return float(xs), float(ys)
        if left_ok or right_ok:
            idx = LEFT_SHOULDER if left_ok else RIGHT_SHOULDER
            return float(pose.keypoints[idx][0]), float(pose.keypoints[idx][1])
        return None

    def _register_strike(self, attacker_id: int, target_id: int, timestamp: float) -> None:
        """Anota un golpe si no fue contado hace un instante (evita contar uno por frame)."""
        pair: Pair = (attacker_id, target_id)
        history = self._strikes.setdefault(pair, deque())
        if history and (timestamp - history[-1]) < self.strike_cooldown_seconds:
            return
        history.append(timestamp)

    def _refresh(
        self,
        timestamp: float,
        poses: Sequence[PersonPose],
        result: AggressionResult,
    ) -> None:
        """Limpia golpes viejos y decide si hay episodio activo o evento nuevo."""
        bboxes = {pose.track_id: pose.bbox for pose in poses}
        for pair in list(self._strikes):
            history = self._strikes[pair]
            while history and (timestamp - history[0]) > self.window_seconds:
                history.popleft()
            if not history:
                self._strikes.pop(pair, None)
                self._alerted.pop(pair, None)
                continue
            count = len(history)
            result.active.append((pair[0], pair[1], count))
            if count >= self.min_strikes and not self._alerted.get(pair, False):
                self._alerted[pair] = True
                attacker_bbox = bboxes.get(pair[0], (0, 0, 0, 0))
                target_bbox = bboxes.get(pair[1], (0, 0, 0, 0))
                result.events.append(
                    AggressionEvent(
                        attacker_id=pair[0],
                        target_id=pair[1],
                        strikes=count,
                        window_seconds=self.window_seconds,
                        attacker_bbox=attacker_bbox,
                        target_bbox=target_bbox,
                    )
                )
