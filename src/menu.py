"""Menú principal de besafe, dibujado con OpenCV (ratón y teclado).

Al arrancar la app se muestra esta ventana con botones grandes para elegir qué hacer:
iniciar la detección (que vigila a la vez persona, caras, caídas y envases), ver cómo
enrolar, ver las últimas alertas, cambiar la fuente de vídeo o salir. Se usa solo
OpenCV para no añadir dependencias.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.alerts import KIND_LABELS
from src.config import resolve_device, resolve_project_path
from src.source_settings import clipboard_text, describe_source, scan_cameras
from src.textutil import to_ascii

# Acciones que devuelve el menú
ACTION_START = "start"
ACTION_PROBE = "probe"
ACTION_ENROLL = "enroll"
ACTION_ALERTS = "alerts"
ACTION_SOURCE = "source"
ACTION_QUIT = "quit"

MENU_WINDOW = "besafe · menú"
CANVAS_W, CANVAS_H = 960, 620
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Paleta BGR
BACKGROUND = (28, 28, 32)
TITLE_COLOR = (255, 255, 255)
SUBTITLE_COLOR = (170, 170, 176)
FOOTER_COLOR = (128, 128, 138)
DIVIDER_COLOR = (70, 70, 80)
BUTTON_BG = (54, 54, 62)
BUTTON_BG_HOVER = (0, 140, 90)
BUTTON_BORDER = (96, 96, 108)
BUTTON_TEXT = (245, 245, 245)
BODY_TEXT = (232, 232, 236)

BUTTON_LEFT = 60
BUTTON_WIDTH = 470
BUTTON_HEIGHT = 56
BUTTON_GAP = 12
BUTTON_TOP = 232

# Opciones del menú: (tecla, acción, etiqueta visible)
# "Iniciar detección" hace todo a la vez: rostro + pose/caídas + envases/riesgo.
MENU_OPTIONS = (
    ("1", ACTION_START, "Iniciar detección"),
    ("2", ACTION_ENROLL, "Cómo enrolar a una persona"),
    ("3", ACTION_ALERTS, "Últimas alertas"),
    ("4", ACTION_SOURCE, "Cámara / fuente de vídeo"),
    ("5", ACTION_QUIT, "Salir"),
)

ENROLL_LINES = [
    "1) Crea una carpeta con el nombre de la persona dentro de data/enroll/:",
    "       data/enroll/Ana/",
    "",
    "2) Copia ahí 5-10 fotos de su cara en distintos ángulos (de frente, 3/4 a",
    "   izquierda y derecha, perfiles). Formatos: .jpg .jpeg .png .webp .bmp",
    "",
    "3) Desde la terminal, con el entorno virtual activado:",
    "       source .venv/bin/activate",
    "       python src/enroll.py                 (todas las personas)",
    "       python src/enroll.py --person Ana    (solo Ana)",
    "",
    "4) Se crea data/embeddings.json. Vuelve al menú e inicia la detección.",
    "",
    "Si tu cara sale como 'Desconocido', baja face_auth.similarity_threshold",
    "en config.yaml (por ejemplo a 0.40) y vuelve a probar.",
]


@dataclass
class _Button:
    """Rectángulo clicable de una opción del menú."""

    key: str
    action: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int


def _put_text(
    canvas: np.ndarray,
    text: str,
    origin,
    scale: float = 0.6,
    color=BODY_TEXT,
    thickness: int = 1,
) -> None:
    """Atajo para cv2.putText con tipografía y suavizado consistentes.

    El texto se convierte a ASCII: las fuentes de OpenCV no dibujan acentos.
    """
    cv2.putText(canvas, to_ascii(text), origin, FONT, scale, color, thickness, cv2.LINE_AA)


def _wrap_text(text: str, max_chars: int = 84) -> List[str]:
    """Parte una línea larga en varias para que quepa en el panel."""
    if len(text) <= max_chars:
        return [text]
    words = text.split(" ")
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _build_buttons() -> List[_Button]:
    """Coloca los botones en una columna con separación constante."""
    buttons: List[_Button] = []
    for index, (key, action, label) in enumerate(MENU_OPTIONS):
        y1 = BUTTON_TOP + index * (BUTTON_HEIGHT + BUTTON_GAP)
        buttons.append(
            _Button(
                key,
                action,
                label,
                BUTTON_LEFT,
                y1,
                BUTTON_LEFT + BUTTON_WIDTH,
                y1 + BUTTON_HEIGHT,
            )
        )
    return buttons


def _hit_test(buttons: List[_Button], x: int, y: int) -> int:
    """Devuelve el índice del botón bajo el punto (x, y) o -1 si no hay ninguno."""
    for index, button in enumerate(buttons):
        if button.x1 <= x <= button.x2 and button.y1 <= y <= button.y2:
            return index
    return -1


def render_menu(buttons: List[_Button], hover_index: int, context: str) -> np.ndarray:
    """Dibuja el lienzo del menú y devuelve la imagen (para imshow o para tests)."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), BACKGROUND, dtype=np.uint8)
    _put_text(canvas, "besafe", (BUTTON_LEFT, 96), scale=1.8, color=TITLE_COLOR, thickness=3)
    _put_text(
        canvas,
        "Vigilancia de caídas, tropiezos y riesgo de derrame",
        (BUTTON_LEFT, 140),
        scale=0.7,
        color=SUBTITLE_COLOR,
    )
    _put_text(canvas, context, (BUTTON_LEFT, 178), scale=0.55, color=FOOTER_COLOR)
    _put_text(
        canvas,
        "La detección vigila a la vez la persona, las caídas y los envases/riesgo.",
        (BUTTON_LEFT, 206),
        scale=0.5,
        color=FOOTER_COLOR,
    )

    for index, button in enumerate(buttons):
        hovered = index == hover_index
        background = BUTTON_BG_HOVER if hovered else BUTTON_BG
        cv2.rectangle(canvas, (button.x1, button.y1), (button.x2, button.y2), background, -1)
        cv2.rectangle(canvas, (button.x1, button.y1), (button.x2, button.y2), BUTTON_BORDER, 1)
        _put_text(
            canvas,
            f"{button.key}    {button.label}",
            (button.x1 + 20, button.y1 + 37),
            scale=0.72,
            color=BUTTON_TEXT,
        )

    _put_text(
        canvas,
        "Selecciona con el ratón o pulsa 1-5  ·  Q para salir",
        (BUTTON_LEFT, CANVAS_H - 26),
        scale=0.5,
        color=FOOTER_COLOR,
    )
    return canvas


def render_text_panel(title: str, lines: List[str]) -> np.ndarray:
    """Dibuja un panel de solo texto (instrucciones o lista de alertas)."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), BACKGROUND, dtype=np.uint8)
    _put_text(canvas, title, (BUTTON_LEFT, 84), scale=1.0, color=TITLE_COLOR, thickness=2)
    cv2.line(canvas, (BUTTON_LEFT, 104), (CANVAS_W - BUTTON_LEFT, 104), DIVIDER_COLOR, 1)

    y = 142
    for raw_line in lines:
        for wrapped in _wrap_text(raw_line):
            _put_text(canvas, wrapped, (BUTTON_LEFT, y), scale=0.52, color=BODY_TEXT)
            y += 26
        y += 4

    _put_text(
        canvas,
        "Pulsa cualquier tecla o haz clic para volver",
        (BUTTON_LEFT, CANVAS_H - 26),
        scale=0.5,
        color=FOOTER_COLOR,
    )
    return canvas


def count_enrolled_people(embeddings_path: str | Path) -> int:
    """Cuenta cuántas personas hay en data/embeddings.json (0 si no existe)."""
    path = resolve_project_path(embeddings_path)
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return len(data.get("people", {})) if isinstance(data, dict) else 0
    except (OSError, json.JSONDecodeError):
        return 0


def read_recent_alert_lines(cfg: dict, max_lines: int = 10) -> List[str]:
    """Lee el log de alertas y devuelve las últimas `max_lines` ya formateadas."""
    alerts_cfg = cfg.get("alerts", {}) or {}
    log_path = resolve_project_path(str(alerts_cfg.get("log_path", "logs/alertas.jsonl")))
    if not log_path.exists():
        return ["Aún no hay alertas registradas."]

    raw_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    if not raw_lines:
        return ["Aún no hay alertas registradas."]

    formatted: List[str] = []
    for entry in raw_lines[-max_lines:]:
        try:
            data = json.loads(entry)
        except json.JSONDecodeError:
            continue
        time_part = str(data.get("timestamp", ""))[-8:]
        kind = KIND_LABELS.get(str(data.get("kind", "")), str(data.get("kind", "")))
        formatted.append(
            f"{time_part}  {kind:<18}  {data.get('person', '?')}  -  {data.get('message', '')}"
        )

    if not formatted:
        return ["Aún no hay alertas registradas."]
    return list(reversed(formatted))  # la más reciente primero


class Menu:
    """Ventana de menú interactiva: hover con el ratón, clic y teclas 1-5 / Q."""

    def __init__(self, cfg: dict, window_name: str = MENU_WINDOW) -> None:
        self.cfg = cfg
        self.window_name = window_name
        self._buttons = _build_buttons()
        self._hover = -1
        self._clicked: Optional[int] = None
        self._info_closed = False
        self._context = self._build_context()

    def _build_context(self) -> str:
        """Línea informativa: fuente configurada, dispositivo y personas enroladas."""
        video_cfg = self.cfg.get("video", {}) or {}
        face_cfg = self.cfg.get("face_auth", {}) or {}
        models_cfg = self.cfg.get("models", {}) or {}
        source_label = describe_source(str(video_cfg.get("source", "0")))
        enrolled = count_enrolled_people(face_cfg.get("embeddings_path", "data/embeddings.json"))
        return (
            f"Fuente: {source_label}  ·  Dispositivo: "
            f"{resolve_device(str(models_cfg.get('device', 'auto')))}  ·  "
            f"Personas enroladas: {enrolled}"
        )

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            self._hover = _hit_test(self._buttons, x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            index = _hit_test(self._buttons, x, y)
            self._hover = index
            if index >= 0:
                self._clicked = index

    def _on_info_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONUP:
            self._info_closed = True

    def choose(self) -> str:
        """Muestra el menú y devuelve la acción elegida."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._on_mouse)
        self._hover = -1
        self._clicked = None
        self._context = self._build_context()

        while True:
            canvas = render_menu(self._buttons, self._hover, self._context)
            cv2.imshow(self.window_name, canvas)
            key = cv2.waitKey(20) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                return ACTION_QUIT
            for button in self._buttons:
                if key == ord(button.key):
                    return button.action
            if self._clicked is not None:
                return self._buttons[self._clicked].action

    def show_info(self, title: str, lines: List[str]) -> None:
        """Muestra un panel de texto hasta pulsar una tecla o hacer clic."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._on_info_mouse)
        self._info_closed = False

        canvas = render_text_panel(title, lines)
        cv2.imshow(self.window_name, canvas)
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key != 255 or self._info_closed:
                return

    def choose_source(self, current_source: str) -> Optional[str]:
        """Panel para elegir la fuente de vídeo. Devuelve la fuente o None si no cambia."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, lambda *_: None)

        # Mensaje previo para que no parezca congelado mientras escanea cámaras
        scanning = render_text_panel(
            "Fuente de vídeo",
            [f"Fuente actual: {current_source}", "", "Buscando cámaras locales..."],
        )
        cv2.imshow(self.window_name, scanning)
        cv2.waitKey(1)

        cameras = scan_cameras()

        lines = [
            f"Fuente actual: {current_source} ({describe_source(current_source)})",
            "",
            "Cámaras locales detectadas (integrada, USB, Continuity Camera):",
        ]
        if cameras:
            for position, camera_index in enumerate(cameras[:9]):
                lines.append(f"    tecla {position + 1}   ->   cámara {camera_index}")
        else:
            lines.append("    (ninguna: revisa los permisos de Cámara del Sistema)")
        lines += [
            "",
            "    tecla U   ->   URL RTSP/HTTP (cámara IP o app de cámara del móvil)",
            "    tecla F   ->   ruta de un vídeo local (.mp4 ...)",
            "",
            "Bluetooth: el vídeo no va por Bluetooth; usa una cámara USB, el iPhone",
            "con Continuity Camera (sale como cámara local) o una app RTSP por Wi-Fi.",
            "",
            "Esc / Q -> volver sin cambiar",
        ]

        while True:
            canvas = render_text_panel("Fuente de vídeo", lines)
            cv2.imshow(self.window_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return None
            if key in (ord("u"), ord("U")):
                text = self._read_text(
                    "URL de la cámara (RTSP/HTTP)",
                    "Escribe la URL (si copiaste algo en el portapapeles, aparece ya puesta):",
                )
                if text:
                    return text
            elif key in (ord("f"), ord("F")):
                text = self._read_text(
                    "Ruta de un vídeo",
                    "Escribe la ruta del fichero de vídeo:",
                )
                if text:
                    return text
            elif ord("1") <= key <= ord("9"):
                position = key - ord("1")
                if position < len(cameras):
                    return str(cameras[position])

    def _read_text(self, title: str, prompt: str) -> Optional[str]:
        """Entrada de texto simple en la ventana (teclado; Enter acepta, Esc cancela)."""
        text = clipboard_text()
        while True:
            canvas = render_text_panel(
                title,
                [
                    prompt,
                    "",
                    text + "|",
                    "",
                    "Enter: aceptar   ·   Backspace: borrar   ·   Esc: cancelar",
                ],
            )
            cv2.imshow(self.window_name, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if key in (13, 10):
                return text.strip() or None
            if key == 27:
                return None
            if key in (8, 127):
                text = text[:-1]
            elif 32 <= key <= 126:
                text += chr(key)