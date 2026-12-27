"""Riesgos generales en la escena: objetos comunes y objetos cortantes.

Usa un YOLO de detección (COCO, 80 clases) para localizar objetos comunes (móvil,
portátil, mochila, caja, silla, cuchillo, tijeras...) y decide con reglas geométricas
si suponen un riesgo:

* **Cortante** (cuchillo, tijeras, tenedor): siempre riesgo alto; el motivo indica si
  además está junto a una persona o en el suelo.
* **Junto a los pies de una persona**: objeto pequeño cerca de algún tobillo -> riesgo
  de tropiezo (riesgo medio).

Un aviso solo se emite si la situación se mantiene `sustain_seconds` (anti-parpadeo) y
no se repite mientras siga igual; cuando desaparece, se puede volver a avisar.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ultralytics import YOLO

from src.config import resolve_device, resolve_weights
from src.fall_detector import PersonPose
from src.spill_risk import LEVEL_HIGH, LEVEL_LOW, LEVEL_MEDIUM, distance_point_to_bbox

# Índices COCO de los tobillos (pies) en los keypoints de la pose
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
# Confianza mínima del keypoint del tobillo para fiarse de él
ANKLE_CONF = 0.35

# Categorías de riesgo que puede devolver el detector
CATEGORY_SHARP = "cortante"
CATEGORY_NEAR_PERSON = "cerca_de_persona"

# Clase COCO de persona (se excluye: ya la analiza FallDetector)
PERSON_CLASS = "person"

# Etiqueta para detecciones de baja confianza: mejor "Desconocido" que inventar clase
UNKNOWN_CLASS = "Desconocido"

# Tamaño de las celdas de la rejilla para agrupar "el mismo aviso" entre frames
HAZARD_CELL_PX = 80


@dataclass
class SceneObject:
    """Objeto común detectado (clase COCO, confianza y caja)."""

    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


@dataclass
class Hazard:
    """Riesgo concreto detectado sobre un objeto de la escena."""

    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    category: str                          # CATEGORY_*
    risk_level: str                        # LEVEL_LOW / LEVEL_MEDIUM / LEVEL_HIGH
    reason: str                            # texto corto para consola y overlay


@dataclass
class HazardResult:
    """Resultado de un ciclo de evaluación de riesgos generales."""

    objects: List[SceneObject]
    hazards: List[Hazard]
    events: List[Hazard]                  # solo los riesgos que acaban de confirmarse


class HazardDetector:
    """Detecta objetos comunes y evalúa riesgos generales con reglas geométricas."""

    def __init__(
        self,
        sharp_classes: Sequence[str] = ("knife", "scissors", "fork"),
        confidence: float = 0.3,
        imgsz: int = 640,
        floor_y_ratio: float = 0.55,
        max_near_object_width: float = 0.30,
        unknown_below: float = 0.45,
        near_person_px: float = 160.0,
        sustain_seconds: float = 1.0,
        model_path: str = "yolo11s.pt",
        device: str = "cpu",
    ) -> None:
        self.sharp_classes = tuple(str(c) for c in sharp_classes)
        self.confidence = float(confidence)
        self.imgsz = int(imgsz)
        self.floor_y_ratio = float(floor_y_ratio)
        self.max_near_object_width = float(max_near_object_width)
        # Por debajo de esta confianza la clase no es fiable: se muestra "Desconocido"
        self.unknown_below = float(unknown_below)
        self.near_person_px = float(near_person_px)
        self.sustain_seconds = float(sustain_seconds)

        self.device = device
        print(f"[hazard_detector] Cargando '{model_path}' en '{device}'...")
        self._model = YOLO(resolve_weights(model_path))

        # Anti-parpadeo: desde cuándo existe cada riesgo (clave = clase + celda)
        self._since: Dict[Tuple[str, int, int], float] = {}
        self._alerted: Dict[Tuple[str, int, int], bool] = {}

    @classmethod
    def from_config(cls, cfg: dict) -> "HazardDetector":
        """Construye el detector con los valores de config.yaml."""
        hazard_cfg = cfg.get("hazard", {}) or {}
        models_cfg = cfg.get("models", {}) or {}
        return cls(
            sharp_classes=tuple(hazard_cfg.get("sharp_classes", ("knife", "scissors", "fork"))),
            confidence=float(hazard_cfg.get("confidence", 0.3)),
            imgsz=int(hazard_cfg.get("imgsz", 640)),
            floor_y_ratio=float(hazard_cfg.get("floor_y_ratio", 0.55)),
            max_near_object_width=float(hazard_cfg.get("max_near_object_width", 0.30)),
            unknown_below=float(hazard_cfg.get("unknown_below", 0.45)),
            near_person_px=float(hazard_cfg.get("near_person_px", 160)),
            sustain_seconds=float(hazard_cfg.get("sustain_seconds", 1.0)),
            model_path=str(models_cfg.get("hazard", "yolo11s.pt")),
            device=resolve_device(str(models_cfg.get("device", "auto"))),
        )

    # ------------------------------------------------------------------ API

    def process(
        self,
        frame: np.ndarray,
        poses: Sequence[PersonPose],
        now: Optional[float] = None,
    ) -> HazardResult:
        """Detecta los objetos del frame y evalúa los riesgos con las reglas."""
        objects = self._detect_objects(frame)
        return self.evaluate(objects, poses, frame.shape, now)

    def evaluate(
        self,
        objects: Sequence[SceneObject],
        poses: Sequence[PersonPose],
        frame_shape: Tuple[int, ...],
        now: Optional[float] = None,
    ) -> HazardResult:
        """Evalúa los riesgos sin ejecutar la red (barato y fácil de probar)."""
        timestamp = time.monotonic() if now is None else now
        frame_height, frame_width = frame_shape[0], frame_shape[1]

        hazards: List[Hazard] = []
        events: List[Hazard] = []
        active_keys = set()

        for obj in objects:
            hazard = self._classify(obj, poses, frame_width, frame_height)
            if hazard is None:
                continue
            hazards.append(hazard)

            key = self._hazard_key(hazard)
            active_keys.add(key)
            since = self._since.setdefault(key, timestamp)
            if not self._alerted.get(key, False) and (timestamp - since) >= self.sustain_seconds:
                self._alerted[key] = True
                events.append(hazard)

        # Los riesgos que ya no están en escena se olvidan (se podrá avisar de nuevo)
        for key in list(self._since):
            if key not in active_keys:
                self._since.pop(key, None)
                self._alerted.pop(key, None)

        return HazardResult(objects=list(objects), hazards=hazards, events=events)

    # ---------------------------------------------------------------- reglas

    def _classify(
        self,
        obj: SceneObject,
        poses: Sequence[PersonPose],
        frame_width: int,
        frame_height: int,
    ) -> Optional[Hazard]:
        """Decide si un objeto es un riesgo según su clase y su posición en el encuadre."""
        threshold = self._obstacle_floor_y(frame_height)

        # 1) Objetos cortantes: siempre peligrosos (más si hay alguien al lado)
        if obj.class_name in self.sharp_classes:
            if self._is_near_person(obj, poses):
                reason = "objeto cortante junto a una persona"
            elif obj.bbox[3] >= threshold:
                reason = "objeto cortante en el suelo"
            else:
                reason = "objeto cortante"
            return Hazard(
                obj.class_name, obj.confidence, obj.bbox,
                CATEGORY_SHARP, LEVEL_HIGH, reason,
            )

        # 2) Objeto pequeño junto a los pies de una persona: riesgo de tropiezo
        #    (se ignora lo que es grande, como una cama o un sofá: no es un tropiezo)
        small_object = obj.width <= self.max_near_object_width * frame_width
        if small_object and self._is_near_ankles(obj, poses):
            return Hazard(
                obj.class_name, obj.confidence, obj.bbox,
                CATEGORY_NEAR_PERSON, LEVEL_MEDIUM, "objeto junto a los pies de una persona",
            )

        return None

    def _obstacle_floor_y(self, frame_height: int) -> float:
        """Y a partir de la cual un objeto se considera que está en el suelo."""
        return self.floor_y_ratio * frame_height

    def _is_near_person(
        self, obj: SceneObject, poses: Sequence[PersonPose]
    ) -> bool:
        """True si la caja del objeto está a menos de `near_person_px` de una persona."""
        for pose in poses:
            if _distance_bbox_to_bbox(obj.bbox, pose.bbox) <= self.near_person_px:
                return True
        return False

    def _is_near_ankles(
        self, obj: SceneObject, poses: Sequence[PersonPose]
    ) -> bool:
        """True si el objeto está pegado a algún tobillo visible de las personas."""
        for pose in poses:
            for index in (LEFT_ANKLE, RIGHT_ANKLE):
                if pose.keypoint_conf[index] < ANKLE_CONF:
                    continue
                ankle = pose.keypoints[index]
                if distance_point_to_bbox(np.asarray(ankle), obj.bbox) <= self.near_person_px:
                    return True
        return False

    def _hazard_key(self, hazard: Hazard) -> Tuple[str, int, int]:
        """Clave para reconocer 'el mismo riesgo' entre frames (clase + celda)."""
        center_x = (hazard.bbox[0] + hazard.bbox[2]) / 2.0
        center_y = (hazard.bbox[1] + hazard.bbox[3]) / 2.0
        return (
            hazard.class_name,
            int(center_x) // HAZARD_CELL_PX,
            int(center_y) // HAZARD_CELL_PX,
        )

    # -------------------------------------------------------------- detección

    def _detect_objects(self, frame: np.ndarray) -> List[SceneObject]:
        """Ejecuta YOLO de detección y devuelve todos los objetos (menos las personas)."""
        results = self._model.predict(
            frame,
            verbose=False,
            conf=self.confidence,
            imgsz=self.imgsz,
            device=self.device,
        )
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        names = result.names
        objects: List[SceneObject] = []
        for index in range(len(boxes)):
            class_id = int(boxes.cls[index])
            class_name = str(names.get(class_id, class_id))
            if class_name == PERSON_CLASS:
                continue
            confidence = float(boxes.conf[index])
            # Si la confianza es baja la clase no es fiable: "Desconocido", sin inventar
            if confidence < self.unknown_below:
                class_name = UNKNOWN_CLASS
            x1, y1, x2, y2 = (int(v) for v in boxes.xyxy[index])
            objects.append(
                SceneObject(
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                )
            )
        return objects


def _distance_bbox_to_bbox(
    a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
) -> float:
    """Distancia mínima entre dos cajas (0 si se solapan o se tocan)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    dy = max(0.0, max(ay1, by1) - min(ay2, by2))
    return math.hypot(dx, dy)
