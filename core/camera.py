"""
core/camera.py — Capture webcam en thread dédié

Utilisation :
    cam = Camera()
    display_frame, mp_frame = cam.get()
    cam.stop()

- display_frame : image flippée (miroir) pour l'affichage HTML
- mp_frame      : même image flippée, utilisée aussi par MediaPipe
                  (cohérence gauche/droite entre affichage et détection)
"""

import cv2
import numpy as np
import threading


class Camera:
    """Capture webcam non-bloquante dans un thread daemon."""

    def __init__(self, device: int = 0, width: int = 640, height: int = 480):
        self._lock    = threading.Lock()
        self._running = True
        self._display: np.ndarray | None = None  # image miroir — pour le frontend
        self._mp_frame: np.ndarray | None = None  # image miroir — pour MediaPipe

        self.cap = cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # toujours la frame la plus récente

        threading.Thread(target=self._run, daemon=True, name="camera").start()

    # ── Thread de capture ──────────────────────────────────────────────────

    def _run(self):
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            frame   = cv2.resize(frame, (640, 480))
            flipped = cv2.flip(frame, 1)   # miroir horizontal
            with self._lock:
                self._display  = flipped.copy()
                self._mp_frame = flipped.copy()  # même image pour cohérence

    # ── API publique ───────────────────────────────────────────────────────

    def get(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Retourne (display_frame, mp_frame).
        Les deux sont l'image miroir : ce que voit l'utilisateur =
        ce que voit MediaPipe → pas d'inversion gauche/droite.
        """
        with self._lock:
            if self._display is None:
                return None, None
            return self._display.copy(), self._mp_frame.copy()

    def stop(self):
        """Arrête le thread de capture et libère la caméra."""
        self._running = False
        self.cap.release()
