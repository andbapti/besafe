"""Utilidades de texto para dibujar con OpenCV.

Las fuentes Hershey de `cv2.putText` solo soportan caracteres ASCII: los acentos, la
ñ o símbolos como «°» se dibujan mal. `to_ascii` convierte cualquier cadena a ASCII
plano para que las etiquetas se lean bien en la ventana.
"""

from __future__ import annotations

import unicodedata

# Símbolos habituales que conviene sustituir por algo legible en ASCII
_REPLACEMENTS = {
    "°": "deg",
    "º": "o",
    "ª": "a",
    "·": "-",
    "•": "-",
    "—": "-",
    "–": "-",
    "…": "...",
    "\u00a0": " ",
}


def to_ascii(text: str) -> str:
    """Devuelve `text` en ASCII plano (sin acentos ni símbolos no soportados)."""
    for source, target in _REPLACEMENTS.items():
        text = text.replace(source, target)
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")
