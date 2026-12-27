"""Gestión de alertas: cooldown por (persona, tipo_alerta) y registro en JSONL.

Cada alerta se imprime en consola, se añade a `logs/alertas.jsonl` (una línea JSON por
alerta, fácil de revisar o analizar después) y queda como "alerta activa" durante unos
segundos para que la ventana de vista previa la pueda mostrar en pantalla.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.config import resolve_project_path

# Tipos de alerta que usa el sistema
KIND_FALL = "caida"
KIND_STUMBLE = "tropiezo"
KIND_SPILL = "riesgo_derrame"
KIND_HAZARD = "peligro"
KIND_FIRE = "fuego"
KIND_AGGRESSION = "agresion"
KIND_TILT_RISK = "inclinacion_riesgo"
KIND_TILT_DANGER = "inclinacion_peligro"

# Etiqueta legible de cada tipo de alerta (para consola y overlay)
KIND_LABELS = {
    KIND_FALL: "PELIGRO: CAÍDA",
    KIND_STUMBLE: "TROPIEZO",
    KIND_SPILL: "RIESGO DE DERRAME",
    KIND_HAZARD: "PELIGRO",
    KIND_FIRE: "PELIGRO: FUEGO",
    KIND_AGGRESSION: "PELIGRO: AGRESIÓN",
    KIND_TILT_RISK: "RIESGO: INCLINACIÓN",
    KIND_TILT_DANGER: "PELIGRO: INCLINACIÓN",
}


@dataclass
class Alert:
    """Una alerta concreta generada en un instante."""

    timestamp: str                         # ISO 8601, hora local
    person: str                            # nombre reconocido o "Desconocido#id"
    kind: str                              # KIND_FALL / KIND_STUMBLE / KIND_SPILL
    message: str
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Representación serializable para el log JSONL."""
        return {
            "timestamp": self.timestamp,
            "person": self.person,
            "kind": self.kind,
            "message": self.message,
            "details": self.details,
        }


class AlertManager:
    """Emite alertas respetando un cooldown por persona y tipo, y las registra."""

    def __init__(
        self,
        cooldown_seconds: float = 10.0,
        log_path: str | Path = "logs/alertas.jsonl",
        display_seconds: float = 4.0,
    ) -> None:
        self.cooldown_seconds = float(cooldown_seconds)
        self.log_path = Path(resolve_project_path(log_path))
        self.display_seconds = float(display_seconds)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Último instante (monotónico) en que se emitió cada (persona, tipo)
        self._last_notified: Dict[Tuple[str, str], float] = {}
        self._active_alert: Optional[Alert] = None
        self._active_since: Optional[float] = None

    @classmethod
    def from_config(cls, cfg: dict) -> "AlertManager":
        """Construye el gestor con los valores de config.yaml."""
        alerts_cfg = cfg.get("alerts", {}) or {}
        return cls(
            cooldown_seconds=float(alerts_cfg.get("cooldown_seconds", 10.0)),
            log_path=str(alerts_cfg.get("log_path", "logs/alertas.jsonl")),
            display_seconds=float(alerts_cfg.get("display_seconds", 4.0)),
        )

    def notify(
        self,
        person: str,
        kind: str,
        message: str,
        details: Optional[Dict[str, object]] = None,
        now: Optional[float] = None,
    ) -> Optional[Alert]:
        """Lanza una alerta si no está en cooldown.

        Devuelve la `Alert` creada o `None` si el cooldown de `(person, kind)` sigue activo.
        """
        current = time.monotonic() if now is None else now
        key = (person, kind)
        last = self._last_notified.get(key)
        if last is not None and (current - last) < self.cooldown_seconds:
            return None

        self._last_notified[key] = current
        alert = Alert(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            person=person,
            kind=kind,
            message=message,
            details=dict(details or {}),
        )

        self._write_log(alert)
        label = KIND_LABELS.get(kind, kind)
        print(f"[ALERTA {alert.timestamp}] {label} · {person}: {message}")

        self._active_alert = alert
        self._active_since = current
        return alert

    def active_alert(self, now: Optional[float] = None) -> Optional[Alert]:
        """Devuelve la última alerta si aún está dentro del tiempo de visualización."""
        if self._active_alert is None or self._active_since is None:
            return None
        current = time.monotonic() if now is None else now
        if (current - self._active_since) > self.display_seconds:
            return None
        return self._active_alert

    def _write_log(self, alert: Alert) -> None:
        """Añade una línea JSON al log de alertas."""
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(alert.to_dict(), ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"[alerts] Aviso: no se pudo escribir el log '{self.log_path}': {exc}")
