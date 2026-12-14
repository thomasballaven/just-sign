"""
server/websocket.py — Serveur WebSocket et boucle de broadcast

Expose :
    run_ws_server()   — lance le serveur dans le thread courant (bloquant)
    broadcast_state() — envoie l'état à tous les clients connectés
    register_state_provider(fn) — enregistre la fonction qui produit le JSON
"""

import asyncio
import json
import websockets
from websockets.server import WebSocketServerProtocol

from server.commands import handle_command

# ── État partagé ───────────────────────────────────────────────────────────
_clients: set[WebSocketServerProtocol] = set()
_state_provider = None   # callable() → str (JSON)


def register_state_provider(fn):
    """
    Enregistre la fonction appelée à chaque tick pour obtenir le JSON d'état.
    Exemple : register_state_provider(lambda: build_state(gs, cam_b64))
    """
    global _state_provider
    _state_provider = fn


# ── Handler de connexion ───────────────────────────────────────────────────

async def _ws_handler(ws: WebSocketServerProtocol):
    """Gère une connexion WebSocket individuelle."""
    _clients.add(ws)
    print(f"✓ Browser connected  ({len(_clients)} client(s))")
    try:
        async for raw in ws:
            try:
                cmd = json.loads(raw)
                handle_command(cmd)
            except json.JSONDecodeError:
                pass
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        _clients.discard(ws)
        print(f"  Browser disconnected ({len(_clients)} client(s))")


# ── Boucle de broadcast ────────────────────────────────────────────────────

async def _broadcast_loop(fps: int = 30):
    global _clients
    """Envoie l'état JSON à tous les clients ~fps fois par seconde."""
    while True:
        if _clients and _state_provider is not None:
            msg  = _state_provider()
            dead = set()
            for ws in list(_clients):
                try:
                    await ws.send(msg)
                except Exception:
                    dead.add(ws)
            _clients -= dead
        await asyncio.sleep(1 / fps)


# ── Point d'entrée ─────────────────────────────────────────────────────────

async def _main_async(host: str, port: int):
    async with websockets.serve(_ws_handler, host, port):
        print(f"✓ WebSocket server  ws://{host}:{port}")
        await _broadcast_loop()


def run_ws_server(host: str = "localhost", port: int = 8765):
    """Lance le serveur WebSocket (bloquant — à appeler dans un thread dédié)."""
    asyncio.run(_main_async(host, port))
