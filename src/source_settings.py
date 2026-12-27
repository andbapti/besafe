"""Selección y persistencia de la fuente de vídeo (cámara integrada, USB, RTSP, fichero).

La fuente elegida en el menú se guarda en `data/settings.json` (no se toca `config.yaml`
para no perder sus comentarios) y se aplica al arrancar, salvo que se pase `--source`.

Bluetooth: el vídeo no viaja por Bluetooth estándar en macOS; una cámara USB, el iPhone
con Continuity Camera o una app de cámara IP (RTSP/HTTP por Wi-Fi) aparecen como cámaras
locales o como URL.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import cv2

from src.config import resolve_project_path

SETTINGS_RELATIVE_PATH = "data/settings.json"
MAX_CAMERA_INDEX = 5


def settings_path() -> Path:
    """Ruta del fichero de ajustes locales (data/settings.json)."""
    return Path(resolve_project_path(SETTINGS_RELATIVE_PATH))


def load_settings(path: Optional[Path] = None) -> dict:
    """Lee data/settings.json (devuelve {} si no existe o está corrupto)."""
    target = Path(path) if path is not None else settings_path()
    if not target.exists():
        return {}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_source(source: str, path: Optional[Path] = None) -> None:
    """Guarda la fuente de vídeo elegida ('0', '1', 'rtsp://...', 'video.mp4')."""
    target = Path(path) if path is not None else settings_path()
    data = load_settings(target)
    data["video_source"] = str(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def saved_source(path: Optional[Path] = None) -> Optional[str]:
    """Fuente guardada en ajustes, o None si no hay ninguna."""
    value = load_settings(path).get("video_source")
    return str(value) if value else None


def scan_cameras(max_index: int = MAX_CAMERA_INDEX) -> List[int]:
    """Índices de cámaras locales que se pueden abrir (integrada, USB, Continuity Camera)."""
    found: List[int] = []
    for index in range(max_index):
        capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        try:
            if capture.isOpened():
                ok, _ = capture.read()
                if ok:
                    found.append(index)
        finally:
            capture.release()
    return found


def clipboard_text(limit: int = 300) -> str:
    """Texto del portapapeles (macOS: pbpaste) para pegar una URL cómodamente."""
    if sys.platform != "darwin":
        return ""
    try:
        result = subprocess.run(
            ["pbpaste"], capture_output=True, text=True, timeout=2.0, check=False
        )
        return result.stdout.strip()[:limit]
    except (OSError, subprocess.SubprocessError):
        return ""


def describe_source(source: str) -> str:
    """Etiqueta corta para mostrar en el menú qué fuente está configurada."""
    text = str(source)
    if text.isdigit():
        return f"Cámara {text}"
    lower = text.lower()
    if lower.startswith(("rtsp://", "http://", "https://")):
        return "Cámara IP (URL)"
    return f"Vídeo: {text}"