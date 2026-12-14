"""
core/sound.py — Gestion audio : musique MP3, beeps, synthèse vocale

Tout est optionnel : si pygame ou pyttsx3 ne sont pas installés,
les fonctions sont des no-ops silencieux.
"""

import threading
import numpy as np

# ── pygame (musique + beeps) ───────────────────────────────────────────────
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    _HAS_PYGAME = True
except Exception:
    _HAS_PYGAME = False

# ── pyttsx3 (Text-To-Speech) ───────────────────────────────────────────────
try:
    import pyttsx3
    _tts = pyttsx3.init()
    _tts.setProperty("rate", 155)
    _HAS_TTS  = True
    _tts_lock = threading.Lock()
except Exception:
    _HAS_TTS = False

# Chemin vers le fichier MP3 (défini par main.py)
_mp3_path: str | None = None


def set_mp3(path: str | None):
    """Définit le chemin du fichier MP3 à utiliser."""
    global _mp3_path
    _mp3_path = path


# ── Musique ────────────────────────────────────────────────────────────────

def music_play(offset: float = 0.0):
    """Lance la musique depuis `offset` secondes."""
    if not (_HAS_PYGAME and _mp3_path):
        return
    try:
        from pathlib import Path
        if not Path(_mp3_path).exists():
            return
        pygame.mixer.music.load(_mp3_path)
        pygame.mixer.music.play(start=offset)
    except Exception:
        pass


def music_stop():
    """Stoppe la musique."""
    if _HAS_PYGAME:
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass


# ── Synthèse vocale ────────────────────────────────────────────────────────

def speak(text: str):
    """Lit `text` à voix haute dans un thread daemon (non-bloquant)."""
    if not _HAS_TTS:
        return
    def _run():
        with _tts_lock:
            _tts.say(text)
            _tts.runAndWait()
    threading.Thread(target=_run, daemon=True).start()


# ── Beeps ──────────────────────────────────────────────────────────────────

def _play_tone(freq: float, duration: float, volume: float = 0.4):
    """Génère et joue un bip sinusoïdal."""
    if not _HAS_PYGAME:
        return
    try:
        sr = 44100
        t  = np.linspace(0, duration, int(sr * duration), endpoint=False)
        w  = (np.sin(2 * np.pi * freq * t) * 32767 * volume).astype(np.int16)
        sound = pygame.sndarray.make_sound(np.column_stack([w, w]))
        sound.play()
    except Exception:
        pass


def beep_ok():
    """Bip aigu — geste correct."""
    _play_tone(freq=880, duration=0.12, volume=0.4)


def beep_fail():
    """Bip grave — geste manqué."""
    _play_tone(freq=220, duration=0.18, volume=0.3)
