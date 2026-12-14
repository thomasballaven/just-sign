"""
core/camera_ws.py — Caméra WebSocket (reçoit les frames du Pi)
Remplace core/camera.py quand on utilise le Pi comme source vidéo.

Usage dans main.py :
    from core.camera_ws import CameraWS
    cam = CameraWS(port=9876)
    cam.start()
    frame_bgr, frame_rgb = cam.get()
"""

import asyncio
import base64
import threading
import numpy as np
import cv2
import websockets


class CameraWS:
    """
    Serveur WebSocket qui reçoit les frames JPEG du Pi
    et les rend disponibles comme une caméra normale.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 9876):
        self.host = host
        self.port = port

        self._frame_bgr  = None
        self._frame_rgb  = None
        self._lock       = threading.Lock()
        self._connected  = False
        self._thread     = None
        self._loop       = None

    # ── Interface publique ────────────────────────────────────────────────

    def start(self):
        """Lance le serveur WebSocket dans un thread daemon."""
        self._thread = threading.Thread(
            target=self._run_server,
            daemon=True,
            name="camera_ws"
        )
        self._thread.start()
        print(f"CameraWS en écoute sur ws://{self.host}:{self.port}/camera")
        print(f"Lance le Pi avec : python3 pi_client.py --host <IP_PC> --port {self.port}")

    def get(self):
        """
        Retourne (frame_bgr, frame_rgb) ou (None, None) si pas encore connecté.
        Compatible avec l'interface de core/camera.py.
        """
        with self._lock:
            # Retourne (bgr, bgr) comme core/camera.py
            # La conversion BGR->RGB est faite dans detection_loop
            return self._frame_bgr, self._frame_bgr

    @property
    def connected(self) -> bool:
        return self._connected

    def stop(self):
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)

    # ── Serveur asyncio ───────────────────────────────────────────────────

    def _run_server(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self):
        async with websockets.serve(
            self._handle_client,
            self.host, self.port,
            max_size=10 * 1024 * 1024,
            ping_interval=5,
            ping_timeout=10,
        ):
            await asyncio.Future()  # tourne indéfiniment

    async def _handle_client(self, ws, path="/"):
        ip = ws.remote_address[0] if ws.remote_address else "?"
        print(f"Pi connecté depuis {ip}")
        self._connected = True

        try:
            async for message in ws:
                # Décoder la frame JPEG base64
                try:
                    if isinstance(message, bytes):
                        jpg = message
                    else:
                        jpg = base64.b64decode(message)

                    arr     = np.frombuffer(jpg, dtype=np.uint8)
                    bgr     = cv2.imdecode(arr, cv2.IMREAD_COLOR)

                    if bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        with self._lock:
                            self._frame_bgr = bgr
                            self._frame_rgb = rgb

                except Exception as e:
                    print(f"Erreur décodage frame : {e}")

        except websockets.exceptions.ConnectionClosed:
            print(f"Pi déconnecté ({ip})")
        finally:
            self._connected = False
