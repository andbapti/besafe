"""Utilidades de configuración compartidas: rutas, carga de config.yaml y dispositivo.

Centraliza aquí lo que necesitan todos los módulos para no duplicar código:
dónde está la raíz del proyecto, cómo se lee config.yaml y qué dispositivo
(MPS en Apple Silicon o CPU) se usa para la inferencia.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

# Raíz del proyecto (la carpeta que contiene src/, config.yaml, data/, logs/...)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Optional[Path] = None) -> dict:
    """Carga config.yaml (por defecto el de la raíz del proyecto)."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        print(f"[config] Aviso: no existe '{path}'; se usan los valores por defecto del código.")
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_device(preference: str = "auto") -> str:
    """Devuelve el dispositivo de inferencia que espera Ultralytics.

    Con "auto" usa la GPU de Apple Silicon (MPS) si está disponible y, si no, CPU.
    Si quieres forzar uno concreto, pon "cpu" o "mps" en config.yaml (models.device).
    """
    if preference and preference != "auto":
        return preference
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def resolve_weights(weights: str) -> str:
    """Devuelve la ruta de los pesos YOLO, priorizando los de la raíz del proyecto.

    Ultralytics guarda por defecto los modelos en la carpeta desde la que se ejecuta;
    así, si los pesos ya existen junto al proyecto, siempre se reutilizan y no se
    vuelven a descargar aunque se lance la app desde otro directorio.
    """
    path = Path(weights)
    if path.is_absolute():
        return str(path)
    project_path = PROJECT_ROOT / path
    if project_path.exists():
        return str(project_path)
    return str(weights)


def resolve_project_path(path: str | Path) -> Path:
    """Convierte una ruta relativa de config.yaml en absoluta respecto a la raíz."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
