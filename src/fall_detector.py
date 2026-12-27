"""Detección temporal de tropiezos y caídas a partir de la pose corporal.

Usa un modelo YOLO de pose (Ultralytics) para localizar personas y sus keypoints
(17 puntos COCO). Para cada persona mantiene un historial corto en memoria
(config `history_seconds`, 1-2 s) con la posición vertical de cadera/hombros y la
inclinación del torso, y dispara eventos:

* **Caída**: bajada brusca de cadera/hombros (velocidad vertical > umbral) seguida
  de una postura horizontal sostenida durante `sustain_seconds`.
* **Tropiezo**: inclinación brusca del torso (cambio rápido de ángulo) mantenida
  brevemente, sin llegar a la postura horizontal de una caída.

Ultralytics integra ByteTrack: con `model.track(persist=True)` cada persona recibe
un `track_id` estable entre frames, que es la clave del historial.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from ultralytics import YOLO

from src.config import resolve_device, resolve_weights

# Índices de los keypoints COCO-17 que devuelve el modelo de pose
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
NUM_KEYPOINTS = 17

# Tipos de evento que puede emitir este módulo
EVENT_FALL = "caida"
EVENT_STUMBLE = "tropiezo"
# Inclinación sostenida: primero riesgo y, si dura más, peligro
EVENT_TILT_RISK = "inclinacion_riesgo"
EVENT_TILT_DANGER = "inclinacion_peligro"

# Segundos sin ver a una persona antes de descartar su historial de memoria
STALE_TRACK_SECONDS = 3.0


@dataclass
class PersonPose:
    """Datos de una persona detectada en el frame actual."""

    track_id: int
    bbox: Tuple[int, int, int, int]        # (x1, y1, x2, y2) en píxeles
    keypoints: np.ndarray                  # forma (17, 2), coordenadas en píxeles
    keypoint_conf: np.ndarray              # forma (17,), confianza de cada punto
    torso_angle_deg: Optional[float]       # 0 = vertical, 90 = horizontal
    hip_y_norm: Optional[float]            # altura de la cadera / altura del frame (0..1)
    drop_velocity: float                   # bajada actual, fracción de altura por segundo
    is_horizontal: bool                    # torso más allá de horizontal_angle_deg
    is_stumbling: bool                     # torso inclinado por encima de stumble_tilt_deg


@dataclass
class FallEvent:
    """Evento puntual de caída, tropiezo o inclinación sostenida."""

    kind: str                              # EVENT_FALL / EVENT_STUMBLE / EVENT_TILT_RISK / EVENT_TILT_DANGER
    track_id: int
    bbox: Tuple[int, int, int, int]
    torso_angle_deg: float
    drop_velocity: float
    reason: str = ""                       # texto explicativo (p. ej. "inclinación sostenida 3 s")
    severity: str = "riesgo"              # "riesgo" o "peligro"


@dataclass
class _TrackHistory:
    """Historial temporal de una persona (muestras, marca de caída y anti-repetición)."""

    # Cada muestra es (tiempo, hip_y_norm, shoulder_y_norm, ángulo_torso)
    samples: Deque[Tuple[float, float, float, float]]
    horizontal_since: Optional[float] = None
    stumble_since: Optional[float] = None
    last_drop_at: Optional[float] = None
    last_drop_velocity: float = 0.0
    fall_alerted: bool = False
    stumble_alerted: bool = False
    inclined_since: Optional[float] = None
    inclined_risk_alerted: bool = False
    inclined_danger_alerted: bool = False


class FallDetector:
    """Analiza la pose de cada persona y emite eventos de caída o tropiezo."""

    def __init__(
        self,
        drop_velocity_threshold: float = 0.45,
        horizontal_angle_deg: float = 55.0,
        sustain_seconds: float = 0.6,
        stumble_tilt_deg: float = 30.0,
        history_seconds: float = 2.0,
        drop_window_seconds: float = 0.3,
        stumble_window_seconds: float = 0.4,
        stumble_sustain_seconds: float = 0.25,
        person_conf: float = 0.5,
        keypoint_conf: float = 0.5,
        lying_aspect_ratio: float = 1.0,
        floor_sustain_seconds: float = 2.0,
        tilt_risk_seconds: float = 1.5,
        tilt_danger_seconds: float = 4.0,
        model_path: str = "yolo11n-pose.pt",
        device: str = "cpu",
    ) -> None:
        self.drop_velocity_threshold = float(drop_velocity_threshold)
        self.horizontal_angle_deg = float(horizontal_angle_deg)
        self.sustain_seconds = float(sustain_seconds)
        self.stumble_tilt_deg = float(stumble_tilt_deg)
        self.history_seconds = float(history_seconds)
        self.drop_window_seconds = float(drop_window_seconds)
        self.stumble_window_seconds = float(stumble_window_seconds)
        self.stumble_sustain_seconds = float(stumble_sustain_seconds)
        self.person_conf = float(person_conf)
        self.keypoint_conf = float(keypoint_conf)
        # Una caja al menos tan ancha como alta indica persona tumbada (no inclinada de pie)
        self.lying_aspect_ratio = float(lying_aspect_ratio)
        # Segundos tumbado en el suelo para avisar aunque no se haya medido la bajada
        self.floor_sustain_seconds = float(floor_sustain_seconds)
        # Escalada de la inclinación: tras N s inclinado -> riesgo; tras M s -> peligro
        self.tilt_risk_seconds = float(tilt_risk_seconds)
        self.tilt_danger_seconds = float(tilt_danger_seconds)

        self.device = device
        print(f"[fall_detector] Cargando '{model_path}' en '{device}'...")
        self._model = YOLO(resolve_weights(model_path))
        self._histories: Dict[int, _TrackHistory] = {}

    @classmethod
    def from_config(cls, cfg: dict) -> "FallDetector":
        """Construye el detector con los valores de config.yaml."""
        fall_cfg = cfg.get("fall_detector", {}) or {}
        models_cfg = cfg.get("models", {}) or {}
        return cls(
            drop_velocity_threshold=float(fall_cfg.get("drop_velocity_threshold", 0.45)),
            horizontal_angle_deg=float(fall_cfg.get("horizontal_angle_deg", 55.0)),
            sustain_seconds=float(fall_cfg.get("sustain_seconds", 0.6)),
            stumble_tilt_deg=float(fall_cfg.get("stumble_tilt_deg", 30.0)),
            history_seconds=float(fall_cfg.get("history_seconds", 2.0)),
            drop_window_seconds=float(fall_cfg.get("drop_window_seconds", 0.3)),
            stumble_window_seconds=float(fall_cfg.get("stumble_window_seconds", 0.4)),
            stumble_sustain_seconds=float(fall_cfg.get("stumble_sustain_seconds", 0.25)),
            person_conf=float(fall_cfg.get("person_conf", 0.5)),
            keypoint_conf=float(fall_cfg.get("keypoint_conf", 0.5)),
            lying_aspect_ratio=float(fall_cfg.get("lying_aspect_ratio", 1.0)),
            floor_sustain_seconds=float(fall_cfg.get("floor_sustain_seconds", 2.0)),
            tilt_risk_seconds=float(fall_cfg.get("tilt_risk_seconds", 1.5)),
            tilt_danger_seconds=float(fall_cfg.get("tilt_danger_seconds", 4.0)),
            model_path=str(models_cfg.get("pose", "yolo11n-pose.pt")),
            device=resolve_device(str(models_cfg.get("device", "auto"))),
        )

    # ------------------------------------------------------------------ API

    def process(
        self, frame: np.ndarray, now: Optional[float] = None
    ) -> Tuple[List[PersonPose], List[FallEvent]]:
        """Detecta la pose de todas las personas del frame y evalúa su postura.

        Devuelve `(poses, eventos)`:
        * `poses`: una `PersonPose` por persona (para pintar el esqueleto y asignarle nombre).
        * `eventos`: lista de `FallEvent` nuevos de este frame (puede ser vacía).
        """
        timestamp = time.monotonic() if now is None else now
        results = self._model.track(
            frame,
            persist=True,
            verbose=False,
            conf=self.person_conf,
            classes=[0],  # solo clase 'person' de COCO
            device=self.device,
        )

        poses: List[PersonPose] = []
        events: List[FallEvent] = []
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0 or result.keypoints is None:
            self._drop_stale_tracks(timestamp)
            return poses, events

        frame_height = frame.shape[0]
        xyxy = boxes.xyxy.cpu().numpy()
        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
        kpts_xy = result.keypoints.xy.cpu().numpy()  # (n, 17, 2)
        if result.keypoints.conf is not None:
            kpts_conf = result.keypoints.conf.cpu().numpy()  # (n, 17)
        else:
            kpts_conf = np.ones(kpts_xy.shape[:2], dtype=np.float32)

        for index in range(len(xyxy)):
            # Si ByteTrack no ha asignado id todavía, usamos el índice como id temporal
            track_id = int(track_ids[index]) if track_ids is not None else index
            x1, y1, x2, y2 = (int(v) for v in xyxy[index])
            pose, event = self._update_person(
                track_id, (x1, y1, x2, y2), kpts_xy[index], kpts_conf[index],
                frame_height, timestamp,
            )
            poses.append(pose)
            if event is not None:
                events.append(event)

        self._drop_stale_tracks(timestamp)
        return poses, events

    # ------------------------------------------------------- lógica por persona

    def _update_person(
        self,
        track_id: int,
        bbox: Tuple[int, int, int, int],
        keypoints: np.ndarray,
        keypoint_conf: np.ndarray,
        frame_height: int,
        timestamp: float,
    ) -> Tuple[PersonPose, Optional[FallEvent]]:
        """Actualiza el historial de una persona y decide si hay evento."""
        angle, hip_y, shoulder_y = self._torso_metrics(keypoints, keypoint_conf, frame_height)
        history = self._histories.get(track_id)
        if history is None:
            history = _TrackHistory(samples=deque())
            self._histories[track_id] = history

        drop_velocity = 0.0
        if angle is not None and hip_y is not None and shoulder_y is not None:
            drop_velocity = self._update_history(history, timestamp, hip_y, shoulder_y, angle)

        # "horizontal" solo si el torso está tumbado Y la caja de la persona es ancha:
        # inclinado de pie (bajarse, agacharse) no es una caída
        torso_horizontal = angle is not None and angle >= self.horizontal_angle_deg
        is_horizontal = torso_horizontal and self._box_is_lying(bbox)
        is_stumbling = (
            angle is not None and angle >= self.stumble_tilt_deg and not is_horizontal
        )

        event: Optional[FallEvent] = None

        # --- Caída: postura horizontal sostenida + bajada brusca reciente ---
        if is_horizontal:
            if history.horizontal_since is None:
                history.horizontal_since = timestamp
                history.fall_alerted = False
            sustained = (timestamp - history.horizontal_since) >= self.sustain_seconds
            recent_drop = (
                history.last_drop_at is not None
                and (timestamp - history.last_drop_at) <= self.history_seconds
            )
            # Tumbado mucho tiempo en el suelo también es caída (aunque no se mida la bajada)
            long_on_floor = (
                (timestamp - history.horizontal_since) >= self.floor_sustain_seconds
            )
            if sustained and (recent_drop or long_on_floor) and not history.fall_alerted:
                history.fall_alerted = True
                event = FallEvent(
                    kind=EVENT_FALL,
                    track_id=track_id,
                    bbox=bbox,
                    torso_angle_deg=float(angle),
                    # Usamos la velocidad pico de la bajada, no la actual (ya en el suelo)
                    drop_velocity=float(history.last_drop_velocity),
                    reason="caída: tumbado en el suelo",
                    severity="peligro",
                )
        else:
            history.horizontal_since = None
            history.fall_alerted = False

        # --- Tropiezo: inclinación brusca del torso mantenida un instante ---
        if is_stumbling:
            if history.stumble_since is None:
                tilt_change = self._recent_tilt_change(history, timestamp)
                if tilt_change >= self.stumble_tilt_deg:
                    history.stumble_since = timestamp
                    history.stumble_alerted = False
            if (
                history.stumble_since is not None
                and not history.stumble_alerted
                and (timestamp - history.stumble_since) >= self.stumble_sustain_seconds
            ):
                history.stumble_alerted = True
                if event is None:  # no duplicamos si ya salió una caída en este frame
                    event = FallEvent(
                        kind=EVENT_STUMBLE,
                        track_id=track_id,
                        bbox=bbox,
                        torso_angle_deg=float(angle),
                        drop_velocity=float(drop_velocity),
                        reason="inclinación brusca del torso",
                        severity="riesgo",
                    )

            # --- Escalada: inclinado mucho tiempo -> primero riesgo, luego peligro ---
            if history.inclined_since is None:
                history.inclined_since = timestamp
                history.inclined_risk_alerted = False
                history.inclined_danger_alerted = False
            inclined_for = timestamp - history.inclined_since
            if (
                event is None
                and inclined_for >= self.tilt_risk_seconds
                and not history.inclined_risk_alerted
            ):
                history.inclined_risk_alerted = True
                event = FallEvent(
                    kind=EVENT_TILT_RISK,
                    track_id=track_id,
                    bbox=bbox,
                    torso_angle_deg=float(angle),
                    drop_velocity=float(drop_velocity),
                    reason=f"inclinación sostenida {inclined_for:.0f} s",
                    severity="riesgo",
                )
            elif (
                event is None
                and inclined_for >= self.tilt_danger_seconds
                and not history.inclined_danger_alerted
            ):
                history.inclined_danger_alerted = True
                event = FallEvent(
                    kind=EVENT_TILT_DANGER,
                    track_id=track_id,
                    bbox=bbox,
                    torso_angle_deg=float(angle),
                    drop_velocity=float(drop_velocity),
                    reason=f"inclinación sostenida {inclined_for:.0f} s",
                    severity="peligro",
                )
        else:
            history.stumble_since = None
            history.stumble_alerted = False
            history.inclined_since = None
            history.inclined_risk_alerted = False
            history.inclined_danger_alerted = False

        pose = PersonPose(
            track_id=track_id,
            bbox=bbox,
            keypoints=keypoints,
            keypoint_conf=keypoint_conf,
            torso_angle_deg=angle,
            hip_y_norm=hip_y,
            drop_velocity=drop_velocity,
            is_horizontal=is_horizontal,
            is_stumbling=is_stumbling,
        )
        return pose, event

    # -------------------------------------------------------------- geometría

    def _box_is_lying(self, bbox: Tuple[int, int, int, int]) -> bool:
        """True si la caja de la persona es al menos tan ancha como alta (tumbada)."""
        x1, y1, x2, y2 = bbox
        width = max(1, int(x2) - int(x1))
        height = max(1, int(y2) - int(y1))
        return (width / height) >= self.lying_aspect_ratio

    def _torso_metrics(
        self, keypoints: np.ndarray, confidences: np.ndarray, frame_height: int
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Calcula (ángulo del torso, cadera_y normalizada, hombros_y normalizada).

        El ángulo es 0° con el torso vertical y 90° con el torso horizontal.
        En coordenadas de imagen la vertical "hacia arriba" es el vector (0, -1).
        """
        shoulder = self._midpoint(keypoints, confidences, LEFT_SHOULDER, RIGHT_SHOULDER)
        hip = self._midpoint(keypoints, confidences, LEFT_HIP, RIGHT_HIP)
        if shoulder is None or hip is None:
            return None, None, None

        vector = shoulder - hip
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            return None, None, None

        # cos(ángulo) = producto escalar con la vertical (0, -1) -> -vector_y / norma
        cos_angle = float(-vector[1] / norm)
        angle = float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))
        return angle, float(hip[1]) / frame_height, float(shoulder[1]) / frame_height

    def _midpoint(
        self, keypoints: np.ndarray, confidences: np.ndarray, idx_a: int, idx_b: int
    ) -> Optional[np.ndarray]:
        """Punto medio de dos keypoints; usa el que se vea si solo hay uno válido."""
        valid_a = confidences[idx_a] >= self.keypoint_conf
        valid_b = confidences[idx_b] >= self.keypoint_conf
        if valid_a and valid_b:
            return (keypoints[idx_a] + keypoints[idx_b]) / 2.0
        if valid_a:
            return np.asarray(keypoints[idx_a], dtype=np.float32)
        if valid_b:
            return np.asarray(keypoints[idx_b], dtype=np.float32)
        return None

    # --------------------------------------------------------------- historial

    def _update_history(
        self,
        history: _TrackHistory,
        timestamp: float,
        hip_y: float,
        shoulder_y: float,
        angle: float,
    ) -> float:
        """Añade la muestra actual y devuelve la velocidad de bajada (fracción/s)."""
        samples = history.samples
        drop_velocity = 0.0

        if samples:
            reference = self._reference_sample(samples, timestamp - self.drop_window_seconds)
            if reference is not None:
                dt = timestamp - reference[0]
                # Evitamos medir con ventanas demasiado cortas (ruido entre frames)
                if dt >= self.drop_window_seconds * 0.5:
                    hip_vel = (hip_y - reference[1]) / dt
                    shoulder_vel = (shoulder_y - reference[2]) / dt
                    drop_velocity = max(hip_vel, shoulder_vel, 0.0)

        samples.append((timestamp, hip_y, shoulder_y, angle))
        while samples and timestamp - samples[0][0] > self.history_seconds:
            samples.popleft()

        if drop_velocity >= self.drop_velocity_threshold:
            history.last_drop_at = timestamp
            history.last_drop_velocity = drop_velocity
        return drop_velocity

    @staticmethod
    def _reference_sample(
        samples: Deque[Tuple[float, float, float, float]], target_time: float
    ) -> Optional[Tuple[float, float, float, float]]:
        """Devuelve la muestra más reciente anterior a `target_time` (o la más antigua)."""
        reference = None
        for sample in samples:
            if sample[0] <= target_time:
                reference = sample
            else:
                break
        return reference if reference is not None else samples[0]

    def _recent_tilt_change(
        self, history: _TrackHistory, timestamp: float
    ) -> float:
        """Cuántos grados ha aumentado la inclinación del torso en la ventana reciente."""
        samples = history.samples
        if len(samples) < 2:
            return 0.0
        reference = self._reference_sample(samples, timestamp - self.stumble_window_seconds)
        if reference is None:
            return 0.0
        return float(samples[-1][3] - reference[3])

    def _drop_stale_tracks(self, timestamp: float) -> None:
        """Elimina de memoria los historiales de personas que ya no están en escena."""
        for track_id in list(self._histories):
            samples = self._histories[track_id].samples
            if samples and timestamp - samples[-1][0] > STALE_TRACK_SECONDS:
                del self._histories[track_id]
