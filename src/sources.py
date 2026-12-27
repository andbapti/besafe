"""Gestión desacoplada de fuentes de vídeo (webcam, USB, archivo local o RTSP).

Para fuentes en vivo (cámaras integradas, USB o streams RTSP/HTTP), lee frames en un
hilo secundario y conserva únicamente el más reciente. Así evitamos acumular latencia
en el buffer si el procesamiento por frame es más lento que los FPS de la cámara.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


SourceType = Union[int, str]


def _normalize_source(source: SourceType) -> Tuple[SourceType, bool]:
    """Convierte el identificador de fuente al tipo que espera OpenCV.

    Devuelve una tupla (fuente_normalizada, es_en_vivo).
    """
    if isinstance(source, int):
        return source, True

    text = str(source).strip()
    if text.isdigit():
        return int(text), True

    lowered = text.lower()
    if lowered.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return text, True

    # Si no es dígito ni URL de streaming, asumimos ruta a archivo de vídeo local
    return text, False


class VideoSource:
    """Lector de vídeo con interfaz unificada y control de latencia para directos."""

    def __init__(
        self,
        source: SourceType = "0",
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
    ) -> None:
        self.raw_source = source
        self.source, self.is_live = _normalize_source(source)

        # En macOS, AVFoundation suele ofrecer mejor estabilidad para webcams locales
        if isinstance(self.source, int) and sys.platform == "darwin":
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"No se pudo abrir la fuente de vídeo: {self.raw_source!r}. "
                "Revisa que la cámara esté conectada y que la terminal tenga "
                "permiso de Cámara en Ajustes del Sistema > Privacidad y seguridad."
            )

        # Intentamos aplicar resolución y FPS solicitados en fuentes de cámara
        if isinstance(self.source, int):
            if width is not None:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps is not None:
                self.cap.set(cv2.CAP_PROP_FPS, fps)

        # Reducir buffer interno en backends que lo soportan (especialmente RTSP)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ok: bool = False
        self._latest_frame_id: int = 0
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

        if self.is_live:
            self._start_reader_thread()

    def _start_reader_thread(self) -> None:
        """Arranca un hilo daemon que mantiene siempre el último frame disponible."""
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        """Lee frames continuamente y sobrescribe el anterior sin encolarlos."""
        while self._running:
            ok, frame = self.cap.read()
            with self._lock:
                self._latest_ok = ok
                if ok:
                    self._latest_frame = frame
                    self._latest_frame_id += 1
            if not ok:
                # Pequeña pausa para evitar saturar la CPU si hay un microcorte RTSP
                time.sleep(0.01)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Devuelve (ok, frame).

        - En fuentes en vivo: devuelve una copia del frame más reciente.
        - En archivos locales: lee el siguiente frame secuencialmente.
        """
        if not self.is_live:
            return self.cap.read()

        with self._lock:
            if not self._latest_ok or self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def frame_id(self) -> int:
        """Número del último frame recibido (sube solo cuando llega uno nuevo).

        Sirve para no repetir la inferencia sobre el mismo frame cuando el bucle va más
        rápido que la cámara. En ficheros (no en vivo) devuelve siempre un valor distinto.
        """
        if not self.is_live:
            self._latest_frame_id += 1
            return self._latest_frame_id

        with self._lock:
            return self._latest_frame_id

    def wait_for_first_frame(self, timeout_seconds: float = 3.0) -> bool:
        """Espera brevemente al primer frame en fuentes en vivo (útil al arrancar)."""
        if not self.is_live:
            return self.is_opened()

        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_ok and self._latest_frame is not None:
                    return True
            time.sleep(0.02)
        return False

    def is_opened(self) -> bool:
        """Indica si la captura sigue abierta."""
        return self.cap.isOpened()

    def release(self) -> None:
        """Detiene el hilo de lectura y libera la cámara/stream limpiamente."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def open_source(
    source: SourceType = "0",
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[int] = None,
) -> VideoSource:
    """Fábrica principal para abrir cualquier fuente de vídeo soportada.

    Ejemplos:
        open_source("0")                         # Webcam integrada del Mac
        open_source(1)                           # Cámara USB secundaria
        open_source("videos/prueba.mp4")         # Archivo de vídeo local
        open_source("rtsp://user:pass@ip/live")  # Cámara IP
    """
    return VideoSource(source=source, width=width, height=height, fps=fps)


def _demo_cli() -> None:
    """Prueba rápida desde terminal: abre la cámara y muestra FPS reales."""
    source_arg = sys.argv[1] if len(sys.argv) > 1 else os.getenv("VISION_SOURCE", "0")
    print(f"[sources] Abriendo fuente de vídeo: {source_arg!r} (pulsa 'q' para salir)...")

    try:
        with open_source(source_arg, width=1280, height=720, fps=30) as cam:
            if not cam.wait_for_first_frame(timeout_seconds=4.0):
                print("[sources] Aviso: no se recibió ningún frame en los primeros 4 segundos.")

            prev_time = time.monotonic()
            fps_smooth = 0.0

            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    if not cam.is_live:
                        print("[sources] Fin del vídeo.")
                        break
                    time.sleep(0.01)
                    continue

                now = time.monotonic()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps_instant = 1.0 / dt
                    fps_smooth = fps_instant if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * fps_instant)

                h, w = frame.shape[:2]
                cv2.putText(
                    frame,
                    f"Fuente: {source_arg} | {w}x{h} | {fps_smooth:.1f} FPS | 'q' salir",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 120),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("besafe - test camara", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()
        print("[sources] Cámara liberada correctamente.")


if __name__ == "__main__":
    _demo_cli()
