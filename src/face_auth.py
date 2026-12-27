"""Reconocimiento facial en tiempo real mediante similitud coseno.

Carga los vectores previamente enrolados en `data/embeddings.json` y compara cada
rostro detectado en el frame actual. Para mantener buenos FPS en Apple Silicon (M4),
solo ejecuta la inferencia facial cada `check_every_n_frames` frames y reutiliza el
último resultado entre medias.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class FaceMatch:
    """Resultado de reconocimiento para un rostro detectado."""

    name: str
    score: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Normaliza un vector a norma L2 = 1 para comparar con producto escalar."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Calcula la similitud coseno entre dos vectores 1D."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    return float(np.dot(a, b))


class FaceAuthenticator:
    """Identifica rostros comparando sus embeddings contra la base local."""

    def __init__(
        self,
        embeddings_path: str | Path = "data/embeddings.json",
        similarity_threshold: float = 0.45,
        check_every_n_frames: int = 5,
        model_name: str = "buffalo_l",
        det_size: Tuple[int, int] = (640, 640),
    ) -> None:
        self.embeddings_path = Path(embeddings_path)
        self.similarity_threshold = float(similarity_threshold)
        self.check_every_n_frames = max(1, int(check_every_n_frames))
        self.model_name = model_name
        self.det_size = det_size

        # Mapa persona -> matriz numpy (num_fotos, dim_embedding) ya normalizada
        self.database: Dict[str, np.ndarray] = self._load_database()
        self._app = None
        self._frame_count = 0
        self._last_matches: List[FaceMatch] = []

    def _load_database(self) -> Dict[str, np.ndarray]:
        """Carga `embeddings.json` si existe; si no, funciona en modo solo 'Desconocido'."""
        if not self.embeddings_path.exists():
            print(
                f"[face_auth] Aviso: no existe '{self.embeddings_path}'. "
                "Ejecuta primero `python src/enroll.py`. Todo rostro aparecerá como 'Desconocido'."
            )
            return {}

        with self.embeddings_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        people_raw = raw.get("people", {}) if isinstance(raw, dict) else {}
        database: Dict[str, np.ndarray] = {}
        for name, vectors in people_raw.items():
            if not vectors:
                continue
            mat = np.asarray(vectors, dtype=np.float32)
            if mat.ndim == 1:
                mat = mat[np.newaxis, :]
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            database[name] = mat / norms

        print(f"[face_auth] Cargadas {len(database)} persona(s) desde '{self.embeddings_path}'.")
        return database

    def warm_up(self) -> None:
        """Carga ahora el modelo de InsightFace (evita el parón de la primera detección)."""
        self._ensure_model_loaded()

    def _ensure_model_loaded(self) -> None:
        """Carga InsightFace bajo demanda la primera vez que se necesita."""
        if self._app is not None:
            return

        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "Falta la librería 'insightface'. Instálala dentro de tu .venv con:\n"
                "  pip install -r requirements.txt"
            ) from exc

        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider") if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]

        # Solo usamos detección + reconocimiento: saltamos landmarks y edad/género,
        # que no hacen falta y hacen perder FPS.
        app = FaceAnalysis(
            name=self.model_name,
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        app.prepare(ctx_id=-1, det_size=self.det_size)
        self._app = app

    def match_embedding(self, embedding: np.ndarray) -> Tuple[str, float]:
        """Compara un embedding contra todos los ángulos guardados y devuelve el mejor."""
        if not self.database:
            return "Desconocido", 0.0

        query = l2_normalize(embedding)
        best_name = "Desconocido"
        best_score = -1.0

        # Al estar normalizados, el producto matriz-vector equivale a la similitud coseno
        for name, matrix in self.database.items():
            scores = matrix @ query
            person_best = float(np.max(scores))
            if person_best > best_score:
                best_score = person_best
                best_name = name

        if best_score >= self.similarity_threshold:
            return best_name, best_score
        return "Desconocido", max(0.0, best_score)

    def detect_and_identify(self, frame: np.ndarray, force: bool = False) -> List[FaceMatch]:
        """Devuelve la lista de rostros identificados en el frame.

        Ejecuta la red solo cada `check_every_n_frames` frames (salvo `force=True`)
        para ahorrar CPU/GPU y mantener fluidez en tiempo real.
        """
        should_run = force or (self._frame_count % self.check_every_n_frames == 0)
        self._frame_count += 1

        if not should_run:
            return self._last_matches

        self._ensure_model_loaded()
        faces = self._app.get(frame)

        matches: List[FaceMatch] = []
        for face in faces:
            x1, y1, x2, y2 = (int(v) for v in face.bbox)
            name, score = self.match_embedding(face.embedding)
            matches.append(FaceMatch(name=name, score=score, bbox=(x1, y1, x2, y2)))

        self._last_matches = matches
        return matches

    @staticmethod
    def primary_person(matches: List[FaceMatch]) -> Optional[FaceMatch]:
        """Devuelve la persona principal (el rostro más grande detectado en escena)."""
        if not matches:
            return None
        return max(
            matches,
            key=lambda m: (m.bbox[2] - m.bbox[0]) * (m.bbox[3] - m.bbox[1]),
        )


def _demo_cli() -> None:
    """Prueba rápida en vivo: reconoce rostros usando la cámara de config.yaml."""
    import sys
    import time
    import yaml

    # Permite ejecutar `python src/face_auth.py` directamente desde la raíz
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.sources import open_source

    cfg_path = root / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    video_cfg = cfg.get("video", {})
    face_cfg = cfg.get("face_auth", {})

    det_size = int(face_cfg.get("det_size", 480))
    auth = FaceAuthenticator(
        embeddings_path=root / face_cfg.get("embeddings_path", "data/embeddings.json"),
        similarity_threshold=face_cfg.get("similarity_threshold", 0.45),
        check_every_n_frames=face_cfg.get("check_every_n_frames", 5),
        det_size=(det_size, det_size),
    )

    source = video_cfg.get("source", "0")
    mirror = bool(video_cfg.get("mirror", True))
    print("[face_auth] Prueba en vivo iniciada. Pulsa 'q' para salir.")

    try:
        with open_source(
            source,
            width=video_cfg.get("width", 1280),
            height=video_cfg.get("height", 720),
            fps=video_cfg.get("fps", 30),
        ) as cam:
            cam.wait_for_first_frame(timeout_seconds=4.0)
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                if mirror:
                    frame = cv2.flip(frame, 1)

                matches = auth.detect_and_identify(frame)
                for m in matches:
                    x1, y1, x2, y2 = m.bbox
                    color = (0, 220, 120) if m.name != "Desconocido" else (0, 140, 255)
                    label = f"{m.name} ({m.score:.2f})"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(24, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow("besafe - test reconocimiento facial", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    _demo_cli()
