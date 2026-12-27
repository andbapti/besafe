"""Ventana de vista previa en un proceso separado.

En macOS, mostrar la ventana con OpenCV (Cocoa/CoreAnimation, escalada a Retina) en el
mismo proceso que usa MPS para las redes hace que las inferencias vayan casi el doble
de lentas. Por eso la ventana se muestra en un proceso hijo: el proceso principal solo
envía el frame por una cola (si el visor va atrasado se descarta el frame anterior),
y el visor devuelve por otra cola las teclas pulsadas ('q' salir, 's' captura).
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
from typing import List

import cv2
import numpy as np


_ORIGINAL_EXCEPTHOOK = threading.excepthook


def _quiet_thread_excepthook(args) -> None:
    """Ignora el BrokenPipeError del hilo emisor de la cola cuando el visor ya cerró."""
    if isinstance(args.exc_value, BrokenPipeError):
        return
    _ORIGINAL_EXCEPTHOOK(args)


threading.excepthook = _quiet_thread_excepthook

# Comandos que el visor envía de vuelta al proceso principal
CMD_QUIT = "quit"
CMD_SNAPSHOT = "snapshot"

# Centinela para pedirle al visor que termine
_STOP = "stop"

QUIT_KEYS = (ord("q"), 27)


def _viewer_loop(frame_queue, command_queue, window_name: str) -> None:
    """Bucle del proceso visor: recibe frames y los muestra hasta 'q' o 'Esc'."""
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    while True:
        try:
            item = frame_queue.get(timeout=0.05)
        except queue.Empty:
            item = None

        if isinstance(item, str) and item == _STOP:
            break
        if item is not None:
            cv2.imshow(window_name, item)

        key = cv2.waitKey(1) & 0xFF
        if key in QUIT_KEYS:
            command_queue.put(CMD_QUIT)
            break
        if key == ord("s"):
            command_queue.put(CMD_SNAPSHOT)

    cv2.destroyAllWindows()


class Viewer:
    """Lanza el proceso visor y le envía frames; recoge las órdenes del teclado."""

    def __init__(self, window_name: str) -> None:
        context = mp.get_context("spawn")
        self._frame_queue = context.Queue(maxsize=1)
        self._command_queue = context.Queue()
        # Si el visor muere mientras se envía un frame, el hilo emisor de la cola
        # recibiría BrokenPipeError y lo imprimiría: con esto se ignora ese caso.
        for pipe in (self._frame_queue, self._command_queue):
            try:
                pipe._ignore_epipe = True
            except AttributeError:
                pass
        self._process = context.Process(
            target=_viewer_loop,
            args=(self._frame_queue, self._command_queue, window_name),
            daemon=True,
        )
        self._process.start()

    def show(self, frame: np.ndarray) -> None:
        """Envía un frame al visor; si aún no mostró el anterior, lo sustituye."""
        if not self._process.is_alive():
            return
        if not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            pass

    def poll_commands(self) -> List[str]:
        """Devuelve las órdenes pendientes del visor (sin bloquear)."""
        commands: List[str] = []
        while True:
            try:
                commands.append(self._command_queue.get_nowait())
            except queue.Empty:
                return commands

    def is_alive(self) -> bool:
        """True mientras el proceso visor siga en marcha."""
        return self._process.is_alive()

    def close(self) -> None:
        """Pide al visor que termine, espera a que lo haga y cierra las colas limpias."""
        if self._process.is_alive():
            try:
                self._frame_queue.put_nowait(_STOP)
            except queue.Full:
                pass
        self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)

        # Si quedaba un frame a medio enviar, el hilo emisor de la cola daría
        # BrokenPipeError al ver que el visor ya no existe: se cierra sin volcar.
        for pipe in (self._frame_queue, self._command_queue):
            pipe.cancel_join_thread()
            pipe.close()
