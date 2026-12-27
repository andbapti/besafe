"""Detección de riesgo de derrame: envase cerca de la mano e inclinado.

Usa un modelo YOLO de segmentación para localizar los envases (`cup`, `bottle`) y
obtener su máscara. Sobre la máscara se calcula la orientación del envase con PCA:
el eje principal (de mayor varianza) indica la dirección del envase, y el ángulo de
ese eje respecto a la vertical de la imagen es la inclinación (0° = de pie, 90° = tumbado).

Niveles de riesgo por persona:
* `bajo`  : no hay ningún envase a distancia de muñeca.
* `medio` : hay un envase cerca de la mano, pero no está inclinado de forma sostenida.
* `alto`  : hay un envase cerca de la mano Y lleva inclinado `sustain_seconds` seguidos
            -> se emite un `SpillEvent` para que `Alerts` lance la alerta.

La distancia se mide de la muñeca al borde de la caja del envase (0 = lo está cogiendo),
y la inferencia del modelo de segmentación se ejecuta cada `check_every_n_frames` frames
para ahorrar GPU (entre medias se reutiliza la última detección).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import resolve_device, resolve_weights
from src.fall_detector import LEFT_WRIST, RIGHT_WRIST, PersonPose

# Niveles de riesgo que se muestran en pantalla
LEVEL_LOW = "bajo"
LEVEL_MEDIUM = "medio"
LEVEL_HIGH = "alto"

# Número mínimo de píxeles de la máscara para calcular su orientación
MIN_MASK_PIXELS = 20


@dataclass
class DetectedObject:
    """Envase detectado en el frame (clase, caja, centro, inclinación y máscara)."""

    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    tilt_angle_deg: float                  # 0 = vertical, 90 = horizontal
    mask: Optional[np.ndarray] = None      # máscara binaria uint8 del tamaño del frame


@dataclass
class SpillState:
    """Estado de riesgo de derrame para una persona en este frame."""

    track_id: int
    risk_level: str                        # LEVEL_LOW / LEVEL_MEDIUM / LEVEL_HIGH
    object_class: Optional[str]
    tilt_angle_deg: float
    distance_px: float                     # distancia muñeca-envase (inf si no hay envase)
    sustain_progress: float                # 0..1 hasta cumplir `sustain_seconds`


@dataclass
class SpillEvent:
    """Evento puntual: envase sostenido cerca de la mano y suficientemente inclinado."""

    track_id: int
    object_class: str
    tilt_angle_deg: float
    distance_px: float


@dataclass
class PourEvent:
    """Envase sostenido inclinado con la mano cerca: posible vertido en curso."""

    class_name: str
    tilt_angle_deg: float
    confidence: float


@dataclass
class SpillResult:
    """Todo lo que devuelve `SpillRiskDetector.process` en un frame."""

    objects: List[DetectedObject]
    states: List[SpillState]
    events: List[SpillEvent]
    pour_events: List[PourEvent] = field(default_factory=list)


def distance_point_to_bbox(point: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    """Distancia euclídea de un punto al rectángulo de la caja (0 si cae dentro)."""
    x1, y1, x2, y2 = bbox
    px, py = float(point[0]), float(point[1])
    nearest_x = min(max(px, x1), x2)
    nearest_y = min(max(py, y1), y2)
    return math.hypot(px - nearest_x, py - nearest_y)


def unrotate_bbox_90_clockwise(
    bbox: Tuple[int, int, int, int], original_height: int
) -> Tuple[int, int, int, int]:
    """Pasa una caja de la imagen girada 90° horario a las coordenadas de la original.

    Al girar 90° horario, un punto (x, y) original acaba en (h - 1 - y, x). Deshaciendo
    el giro: (x, y) = (y', original_height - 1 - x').
    """
    x1, y1, x2, y2 = bbox
    corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    xs = []
    ys = []
    for x_rot, y_rot in corners:
        xs.append(y_rot)
        ys.append(original_height - 1 - x_rot)
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


class SpillRiskDetector:
    """Evalúa el riesgo de derrame para cada persona del frame."""

    def __init__(
        self,
        target_classes: Tuple[str, ...] = ("cup", "bottle"),
        confidence: float = 0.25,
        hand_distance_px: float = 140.0,
        tilt_angle_deg: float = 22.0,
        sustain_seconds: float = 0.6,
        wrist_conf: float = 0.4,
        min_elongation: float = 1.2,
        check_every_n_frames: int = 2,
        imgsz: int = 640,
        rotate_fallback: bool = True,
        pour_angle_deg: float = 45.0,
        pour_sustain_seconds: float = 1.5,
        pour_lying_angle_deg: float = 75.0,
        floor_y_ratio: float = 0.55,
        model_path: str = "yolo11n-seg.pt",
        device: str = "cpu",
    ) -> None:
        self.target_classes = tuple(target_classes)
        self.confidence = float(confidence)
        self.hand_distance_px = float(hand_distance_px)
        self.tilt_angle_deg = float(tilt_angle_deg)
        self.sustain_seconds = float(sustain_seconds)
        self.wrist_conf = float(wrist_conf)
        self.min_elongation = float(min_elongation)
        self.check_every_n_frames = max(1, int(check_every_n_frames))
        self.imgsz = int(imgsz)
        # Si la pasada normal no encuentra envases, reintentar con la imagen girada 90°
        self.rotate_fallback = bool(rotate_fallback)
        # Vertido en curso: envase inclinado (>= pour_angle_deg) sostenido con la mano cerca.
        # Un envase casi tumbado (>= pour_lying_angle_deg) y en la zona baja (mesa/suelo)
        # se considera tumbado, no vertiendo.
        self.pour_angle_deg = float(pour_angle_deg)
        self.pour_sustain_seconds = float(pour_sustain_seconds)
        self.pour_lying_angle_deg = float(pour_lying_angle_deg)
        self.floor_y_ratio = float(floor_y_ratio)
        self._pour_since: Optional[float] = None
        self._pour_alerted: bool = False

        self.device = device
        print(f"[spill_risk] Cargando '{model_path}' en '{device}'...")
        self._model = YOLO(resolve_weights(model_path))

        # Traducimos los nombres de clase (cup, bottle) a los ids del modelo COCO
        self._class_ids = [
            idx for idx, name in self._model.names.items() if name in self.target_classes
        ]
        if not self._class_ids:
            print(
                f"[spill_risk] Aviso: no se encontraron las clases {self.target_classes} "
                "en el modelo; no se detectará ningún envase."
            )

        # Estado temporal por persona (track_id): desde cuándo está inclinado y si ya alertó
        self._tilt_since: Dict[int, float] = {}
        self._alerted: Dict[int, bool] = {}

        # Detecciones del último frame en que se ejecutó YOLO (se reutilizan si se salta)
        self._frame_count = 0
        self._last_objects: List[DetectedObject] = []

    @classmethod
    def from_config(cls, cfg: dict) -> "SpillRiskDetector":
        """Construye el detector con los valores de config.yaml."""
        spill_cfg = cfg.get("spill_risk", {}) or {}
        models_cfg = cfg.get("models", {}) or {}
        return cls(
            target_classes=tuple(spill_cfg.get("target_classes", ("cup", "bottle"))),
            confidence=float(spill_cfg.get("confidence", 0.25)),
            hand_distance_px=float(spill_cfg.get("hand_distance_px", 140)),
            tilt_angle_deg=float(spill_cfg.get("tilt_angle_deg", 22.0)),
            sustain_seconds=float(spill_cfg.get("sustain_seconds", 0.6)),
            wrist_conf=float(spill_cfg.get("wrist_conf", 0.4)),
            min_elongation=float(spill_cfg.get("min_elongation", 1.2)),
            check_every_n_frames=int(spill_cfg.get("check_every_n_frames", 2)),
            imgsz=int(spill_cfg.get("imgsz", 640)),
            rotate_fallback=bool(spill_cfg.get("rotate_fallback", True)),
            pour_angle_deg=float(spill_cfg.get("pour_angle_deg", 45.0)),
            pour_sustain_seconds=float(spill_cfg.get("pour_sustain_seconds", 1.5)),
            pour_lying_angle_deg=float(spill_cfg.get("pour_lying_angle_deg", 75.0)),
            floor_y_ratio=float(spill_cfg.get("floor_y_ratio", 0.55)),
            model_path=str(models_cfg.get("objects", "yolo11n-seg.pt")),
            device=resolve_device(str(models_cfg.get("device", "auto"))),
        )

    # ------------------------------------------------------------------ API

    def process(
        self, frame: np.ndarray, poses: List[PersonPose], now: Optional[float] = None
    ) -> SpillResult:
        """Detecta envases y evalúa el riesgo (atajo para pruebas y modo diagnóstico).

        La inferencia del modelo de segmentación se ejecuta cada
        `check_every_n_frames` frames (entre medias se reutiliza la última detección).
        En la app el bucle principal llama directamente a `detect_objects` (cuando toca)
        y a `evaluate` (en todos los frames), para poder repartir el trabajo de GPU.
        """
        timestamp = time.monotonic() if now is None else now
        self._frame_count += 1
        run_detection = (
            self._frame_count == 1
            or self._frame_count % self.check_every_n_frames == 0
        )
        if run_detection:
            self._last_objects = self.detect_objects(frame)
        return self.evaluate(poses, self._last_objects, timestamp, frame_shape=frame.shape)

    def evaluate(
        self,
        poses: List[PersonPose],
        objects: List[DetectedObject],
        now: Optional[float] = None,
        frame_shape: Optional[Tuple[int, ...]] = None,
    ) -> SpillResult:
        """Calcula el estado de riesgo de cada persona frente a objetos ya detectados.

        No ejecuta la red: es barato, así que el bucle principal puede llamarlo en
        todos los frames aunque la detección de objetos se haga cada 2.
        """
        timestamp = time.monotonic() if now is None else now

        states: List[SpillState] = []
        events: List[SpillEvent] = []
        for pose in poses:
            state, event = self._evaluate_person(pose, objects, timestamp)
            states.append(state)
            if event is not None:
                events.append(event)

        # Limpieza: personas que ya no aparecen en el frame
        active_ids = {pose.track_id for pose in poses}
        for track_id in list(self._tilt_since):
            if track_id not in active_ids:
                self._tilt_since.pop(track_id, None)
                self._alerted.pop(track_id, None)

        pour_events: List[PourEvent] = []
        pour_event = self._evaluate_pour(poses, objects, timestamp, frame_shape)
        if pour_event is not None:
            pour_events.append(pour_event)

        return SpillResult(
            objects=objects, states=states, events=events, pour_events=pour_events
        )

    def _evaluate_pour(
        self,
        poses: Sequence[PersonPose],
        objects: List[DetectedObject],
        timestamp: float,
        frame_shape: Optional[Tuple[int, ...]],
    ) -> Optional[PourEvent]:
        """Detecta un vertido en curso: envase inclinado sostenido con la mano cerca.

        Se excluye el envase tumbado (casi horizontal) en la zona baja de la imagen
        (mesa o suelo), que está apoyado, no vertiendo.
        """
        candidate: Optional[DetectedObject] = None
        for obj in objects:
            if obj.tilt_angle_deg < self.pour_angle_deg:
                continue
            if not self._has_wrist_near(obj, poses):
                continue
            frame_height = float(frame_shape[0]) if frame_shape else None
            if (
                frame_height is not None
                and obj.tilt_angle_deg >= self.pour_lying_angle_deg
                and obj.bbox[3] >= self.floor_y_ratio * frame_height
            ):
                continue  # tumbado sobre una superficie: no está vertiendo
            if candidate is None or obj.tilt_angle_deg > candidate.tilt_angle_deg:
                candidate = obj

        if candidate is None:
            self._pour_since = None
            self._pour_alerted = False
            return None

        if self._pour_since is None:
            self._pour_since = timestamp
            self._pour_alerted = False
        elapsed = timestamp - self._pour_since
        if not self._pour_alerted and elapsed >= self.pour_sustain_seconds:
            self._pour_alerted = True
            return PourEvent(
                class_name=candidate.class_name,
                tilt_angle_deg=candidate.tilt_angle_deg,
                confidence=candidate.confidence,
            )
        return None

    def _has_wrist_near(self, obj: DetectedObject, poses: Sequence[PersonPose]) -> bool:
        """True si alguna muñeca visible está a `hand_distance_px` del envase."""
        for pose in poses:
            for wrist in self._visible_wrists(pose):
                if distance_point_to_bbox(wrist, obj.bbox) <= self.hand_distance_px:
                    return True
        return False

    def describe_all(self, frame: np.ndarray, conf: float = 0.1) -> List[str]:
        """Diagnóstico: todo lo que detecta YOLO-seg (cualquier clase) con confianza baja.

        Devuelve una lista de textos tipo 'bottle(0.43)'. Sirve para ver si el modelo
        está viendo el envase cuando no supera el umbral de confianza normal.
        """
        results = self._model.predict(
            frame, verbose=False, conf=conf, imgsz=self.imgsz, device=self.device
        )
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        names = result.names
        detections: List[str] = []
        for index in range(len(boxes)):
            class_id = int(boxes.cls[index])
            class_name = names.get(class_id, class_id)
            detections.append(f"{class_name}({float(boxes.conf[index]):.2f})")
        return detections

    # ------------------------------------------------------ lógica por persona

    def _evaluate_person(
        self, pose: PersonPose, objects: List[DetectedObject], timestamp: float
    ) -> Tuple[SpillState, Optional[SpillEvent]]:
        """Calcula el nivel de riesgo de una persona frente a los objetos detectados."""
        wrists = self._visible_wrists(pose)
        nearest, distance = self._nearest_object(wrists, objects)

        if nearest is None or distance > self.hand_distance_px:
            # Sin envase cerca de las manos: riesgo bajo y reiniciamos el contador
            self._tilt_since.pop(pose.track_id, None)
            self._alerted.pop(pose.track_id, None)
            return (
                SpillState(pose.track_id, LEVEL_LOW, None, 0.0, float("inf"), 0.0),
                None,
            )

        is_tilted = nearest.tilt_angle_deg >= self.tilt_angle_deg
        event: Optional[SpillEvent] = None

        if is_tilted:
            since = self._tilt_since.setdefault(pose.track_id, timestamp)
            elapsed = timestamp - since
            progress = min(1.0, elapsed / self.sustain_seconds) if self.sustain_seconds > 0 else 1.0

            if elapsed >= self.sustain_seconds:
                level = LEVEL_HIGH
                if not self._alerted.get(pose.track_id, False):
                    self._alerted[pose.track_id] = True
                    event = SpillEvent(
                        track_id=pose.track_id,
                        object_class=nearest.class_name,
                        tilt_angle_deg=nearest.tilt_angle_deg,
                        distance_px=distance,
                    )
            else:
                level = LEVEL_MEDIUM
        else:
            # Cerca pero sin inclinación sostenida: riesgo medio y se reinicia el contador
            self._tilt_since.pop(pose.track_id, None)
            self._alerted.pop(pose.track_id, None)
            level = LEVEL_MEDIUM
            progress = 0.0

        state = SpillState(
            track_id=pose.track_id,
            risk_level=level,
            object_class=nearest.class_name,
            tilt_angle_deg=nearest.tilt_angle_deg,
            distance_px=distance,
            sustain_progress=progress,
        )
        return state, event

    def _visible_wrists(self, pose: PersonPose) -> List[np.ndarray]:
        """Muñecas de la persona con confianza suficiente."""
        wrists: List[np.ndarray] = []
        for index in (LEFT_WRIST, RIGHT_WRIST):
            if pose.keypoint_conf[index] >= self.wrist_conf:
                wrists.append(pose.keypoints[index])
        return wrists

    @staticmethod
    def _nearest_object(
        wrists: List[np.ndarray], objects: List[DetectedObject]
    ) -> Tuple[Optional[DetectedObject], float]:
        """Envase más cercano a cualquiera de las muñecas y su distancia en píxeles.

        La distancia se mide de la muñeca al borde de la caja del envase: si la muñeca
        cae dentro de la caja, la distancia es 0 (la persona lo está sosteniendo).
        """
        nearest: Optional[DetectedObject] = None
        best = float("inf")
        for obj in objects:
            for wrist in wrists:
                distance = distance_point_to_bbox(wrist, obj.bbox)
                if distance < best:
                    best = distance
                    nearest = obj
        return nearest, best

    # -------------------------------------------------------------- detección

    def detect_objects(self, frame: np.ndarray) -> List[DetectedObject]:
        """Detecta envases; si no encuentra ninguno, reintenta con la imagen girada 90°.

        YOLO está entrenado sobre todo con envases de pie, así que una botella tumbada a
        menudo no se detecta. Girando la imagen 90° la botella queda en vertical y el
        modelo suele verla. Cajas y máscaras se devuelven en coordenadas del frame real.
        """
        objects = self._predict_objects(frame)
        if objects or not self.rotate_fallback:
            return objects
        return self._detect_objects_rotated(frame)

    def _detect_objects_rotated(self, frame: np.ndarray) -> List[DetectedObject]:
        """Reintento con la imagen girada 90° (para botellas tumbadas)."""
        rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        rotated_objects = self._predict_objects(rotated)
        if not rotated_objects:
            return []

        original_height = frame.shape[0]
        objects: List[DetectedObject] = []
        for obj in rotated_objects:
            mask = None
            if obj.mask is not None:
                mask = cv2.rotate(obj.mask, cv2.ROTATE_90_COUNTERCLOCKWISE)
            bbox = unrotate_bbox_90_clockwise(obj.bbox, original_height)
            center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
            tilt = 0.0
            if mask is not None:
                tilt, mask_center = self._mask_orientation(mask)
                if mask_center is not None:
                    center = mask_center
            objects.append(
                DetectedObject(
                    class_name=obj.class_name,
                    confidence=obj.confidence,
                    bbox=bbox,
                    center=center,
                    tilt_angle_deg=tilt,
                    mask=mask,
                )
            )
        return objects

    def _predict_objects(self, frame: np.ndarray) -> List[DetectedObject]:
        """Ejecuta YOLO-seg sobre la imagen y convierte cada detección en DetectedObject."""
        if not self._class_ids:
            return []

        results = self._model.predict(
            frame,
            verbose=False,
            conf=self.confidence,
            classes=self._class_ids,
            imgsz=self.imgsz,
            device=self.device,
        )
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        masks_xy = result.masks.xy if result.masks is not None else []
        names = result.names
        objects: List[DetectedObject] = []

        for index in range(len(boxes)):
            class_id = int(boxes.cls[index])
            class_name = str(names.get(class_id, class_id))
            conf = float(boxes.conf[index])
            x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[index])
            bbox = (int(x1), int(y1), int(x2), int(y2))
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

            mask: Optional[np.ndarray] = None
            tilt = 0.0
            polygon = masks_xy[index] if index < len(masks_xy) else None
            if polygon is not None and len(polygon) >= 3:
                # Rellenamos el polígono (coordenadas del frame original) en una máscara
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
                tilt, mask_center = self._mask_orientation(mask)
                if mask_center is not None:
                    center = mask_center

            objects.append(
                DetectedObject(
                    class_name=class_name,
                    confidence=conf,
                    bbox=bbox,
                    center=center,
                    tilt_angle_deg=tilt,
                    mask=mask,
                )
            )
        return objects

    def _mask_orientation(
        self, mask: np.ndarray
    ) -> Tuple[float, Optional[Tuple[float, float]]]:
        """Inclinación del envase respecto a la vertical (grados) y centro de la máscara.

        Usa PCA sobre los píxeles de la máscara: el eje propio de mayor autovalor
        es la dirección del envase. Si la máscara es casi circular el ángulo no es
        fiable y se devuelve 0° (no se considera inclinado).
        """
        pixels_yx = np.argwhere(mask > 0)
        if len(pixels_yx) < MIN_MASK_PIXELS:
            return 0.0, None

        # argwhere devuelve (fila, columna) = (y, x); lo pasamos a (x, y)
        points = pixels_yx[:, ::-1].astype(np.float32)
        center = points.mean(axis=0)
        centered = points - center

        covariance = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)  # orden creciente
        principal_axis = eigenvectors[:, 1]
        elongation = math.sqrt(max(eigenvalues[1], 1e-6) / max(eigenvalues[0], 1e-6))

        center_xy = (float(center[0]), float(center[1]))
        if elongation < self.min_elongation:
            return 0.0, center_xy

        # Ángulo del eje principal respecto a la vertical (eje Y de la imagen)
        angle = math.degrees(math.atan2(abs(float(principal_axis[0])), abs(float(principal_axis[1]))))
        return float(angle), center_xy
