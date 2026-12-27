"""Script CLI de enrolamiento facial multiángulo para besafe.

Lee las fotografías guardadas en `data/enroll/<nombre_persona>/` (por ejemplo:
frente, 3/4 izquierda/derecha y perfiles), extrae el embedding de cada rostro
usando InsightFace y guarda los vectores normalizados en `data/embeddings.json`.

Uso:
    python src/enroll.py                  # Procesa todas las carpetas de data/enroll/
    python src/enroll.py --person Ana     # Procesa/actualiza solo la carpeta 'Ana'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

# Extensiones de imagen soportadas para el enrolamiento
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_config(config_path: Path) -> dict:
    """Carga el archivo de configuración YAML del proyecto."""
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def create_face_analyzer(model_name: str = "buffalo_l", det_size: Tuple[int, int] = (640, 640)):
    """Inicializa el analizador facial de InsightFace compatible con Apple Silicon."""
    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        raise RuntimeError(
            "Falta la librería 'insightface'. Instálala dentro de tu .venv con:\n"
            "  pip install -r requirements.txt"
        ) from exc

    import onnxruntime as ort

    # En macOS arm64 usamos CoreML si está disponible; si no, CPU es muy rápido en M4
    available = ort.get_available_providers()
    providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider") if p in available]
    if not providers:
        providers = ["CPUExecutionProvider"]

    print(f"[enroll] Cargando modelo '{model_name}' con providers: {providers}")
    # Solo detección + reconocimiento (los landmarks y edad/género no se usan)
    app = FaceAnalysis(
        name=model_name,
        providers=providers,
        allowed_modules=["detection", "recognition"],
    )
    # ctx_id=-1 evita buscar CUDA; en Mac no hay GPU NVIDIA
    app.prepare(ctx_id=-1, det_size=det_size)
    return app


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Normaliza un vector a longitud 1 para comparar luego con similitud coseno."""
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


def select_largest_face(faces):
    """Devuelve el rostro de mayor área en la imagen (evita caras pequeñas de fondo)."""
    if not faces:
        return None
    return max(
        faces,
        key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]),
    )


def load_existing_db(embeddings_path: Path, model_name: str) -> dict:
    """Carga la base de embeddings existente o devuelve una estructura nueva."""
    if embeddings_path.exists():
        try:
            with embeddings_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "people" in data:
                return data
        except (json.JSONDecodeError, OSError):
            print(f"[enroll] Aviso: no se pudo leer {embeddings_path}; se creará de nuevo.")
    return {"version": 1, "model": model_name, "people": {}}


def enroll_person(app, person_dir: Path) -> List[List[float]]:
    """Extrae embeddings normalizados de todas las fotos válidas de una persona."""
    images = sorted(
        p for p in person_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        print(f"[enroll] Sin imágenes válidas en {person_dir}")
        return []

    embeddings: List[List[float]] = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [omitida] No se pudo abrir: {img_path.name}")
            continue

        faces = app.get(img)
        face = select_largest_face(faces)
        if face is None:
            print(f"  [omitida] No se detectó ningún rostro en: {img_path.name}")
            continue

        emb = l2_normalize(face.embedding)
        embeddings.append(emb.tolist())
        extra = f" ({len(faces)} rostros; se tomó el mayor)" if len(faces) > 1 else ""
        print(f"  [ok] {img_path.name}{extra}")

    return embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera data/embeddings.json a partir de las fotos en data/enroll/<persona>/."
    )
    parser.add_argument(
        "--enroll-dir",
        type=Path,
        default=Path("data/enroll"),
        help="Carpeta raíz con subcarpetas por persona (por defecto: data/enroll).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta de salida de embeddings.json (por defecto: la de config.yaml).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Ruta al archivo config.yaml.",
    )
    parser.add_argument(
        "--person",
        type=str,
        default=None,
        help="Si se indica, procesa y actualiza solo esa persona.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="buffalo_l",
        help="Nombre del paquete de modelos de InsightFace (por defecto: buffalo_l).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    output_path = args.output
    if output_path is None:
        output_path = Path(cfg.get("face_auth", {}).get("embeddings_path", "data/embeddings.json"))

    if not args.enroll_dir.exists():
        raise SystemExit(
            f"[enroll] No existe la carpeta '{args.enroll_dir}'. "
            "Crea subcarpetas con tus fotos en data/enroll/<nombre>/."
        )

    if args.person:
        target_dir = args.enroll_dir / args.person
        if not target_dir.is_dir():
            raise SystemExit(f"[enroll] No existe la carpeta de la persona: {target_dir}")
        person_dirs = [target_dir]
    else:
        person_dirs = sorted(p for p in args.enroll_dir.iterdir() if p.is_dir())

    if not person_dirs:
        raise SystemExit(
            f"[enroll] No hay subcarpetas en '{args.enroll_dir}'.\n"
            "Ejemplo: coloca 5-10 fotos (frente, 3/4, perfiles) en data/enroll/tu_nombre/."
        )

    app = create_face_analyzer(model_name=args.model)

    # Si se usa --person conservamos a las demás personas ya enroladas
    if args.person:
        db = load_existing_db(output_path, args.model)
    else:
        db = {"version": 1, "model": args.model, "people": {}}

    db["model"] = args.model
    people: Dict[str, List[List[float]]] = db.setdefault("people", {})

    total_saved = 0
    for person_dir in person_dirs:
        name = person_dir.name
        print(f"\n[enroll] Procesando '{name}'...")
        embs = enroll_person(app, person_dir)
        if embs:
            people[name] = embs
            total_saved += len(embs)
            print(f"[enroll] Guardados {len(embs)} embeddings para '{name}'.")
        else:
            print(f"[enroll] Aviso: no se guardaron embeddings para '{name}'.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False)

    print(
        f"\n[enroll] Listo: {len(people)} persona(s), {total_saved} embedding(s) "
        f"en '{output_path}'."
    )


if __name__ == "__main__":
    main()
