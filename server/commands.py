"""
server/commands.py — Traitement des commandes du frontend
"""

import time
import webbrowser
from collections import deque

from core.game_state import GS, SEQ_LEN
from core.sound      import set_mp3, music_play, music_stop, speak
from data.letters    import LETTERS, LETTER_VIDEO
from data.words      import WORDS, WORD_VIDEO, WORD_MODES

_gs: GS | None       = None
_catalog: list       = []


def set_game_state(gs: GS):
    global _gs
    _gs = gs


def set_song_catalog(catalog: list):
    global _catalog
    _catalog = catalog


def handle_command(cmd: dict):
    if _gs is None:
        return
    if cmd.get("action") == "key":
        _handle_key(cmd.get("key", ""), cmd)


def _handle_key(key: str, cmd: dict):
    gs = _gs

    match key:
        case "quit":
            import os; os._exit(0)

        case "menu":
            music_stop()
            gs.screen = "menu"
            gs.paused = False

        case "pause":
            if gs.screen in ("train", "song"):
                gs.paused = not gs.paused

        # ── Menu navigation ────────────────────────────────────────────────
        case "sel":
            if gs.screen == "menu":
                gs.menu_sel = int(cmd.get("val", 0))

        case "left":
            if gs.screen == "menu":
                gs.menu_sel = (gs.menu_sel - 1) % 3

        case "right":
            if gs.screen == "menu":
                gs.menu_sel = (gs.menu_sel + 1) % 3

        # Sélection d'une chanson dans le sous-menu song
        case "sel_song":
            if gs.screen == "menu":
                gs.song_catalog_idx = int(cmd.get("val", 0))

        case "play":
            if gs.screen == "menu":
                _start_mode(gs, gs.menu_sel)

        # ── Train ──────────────────────────────────────────────────────────
        case "next":
            if gs.screen == "train" and gs.train_items:
                gs.train_idx = min(len(gs.train_items) - 1, gs.train_idx + 1)
                _reset_train_frame(gs)

        case "prev":
            if gs.screen == "train" and gs.train_items:
                gs.train_idx = max(0, gs.train_idx - 1)
                _reset_train_frame(gs)

        case "video":
            if gs.screen == "train" and gs.train_items:
                item = gs.train_items[gs.train_idx]
                url  = LETTER_VIDEO if gs.train_mode == "letters" else WORD_VIDEO.get(item, "")
                if url:
                    webbrowser.open(url)

        # ── Song ───────────────────────────────────────────────────────────
        case "song_replay":
            if gs.screen == "song" and gs.song_phase == "score":
                _restart_song(gs)


def _start_mode(gs: GS, sel: int):
    if sel == 0:
        gs.screen = "train"; gs.train_mode = "letters"; gs.mode = "letters"
        gs.train_items = list(LETTERS); gs.train_stars = [0] * len(LETTERS)
        _reset_train_full(gs)
    elif sel == 1:
        gs.screen = "train"; gs.train_mode = "words"; gs.mode = "words"
        gs.train_items = list(WORDS); gs.train_stars = [0] * len(WORDS)
        _reset_train_full(gs)
    elif sel == 2:
        music_stop()
        gs.screen = "song"; gs.mode = "song"
        _restart_song(gs)
        # Charger le bon mp3
        if _catalog and gs.song_catalog_idx < len(_catalog):
            set_mp3(_catalog[gs.song_catalog_idx].get("mp3", ""))
            music_play(0.0)


def _reset_train_full(gs: GS):
    import time
    gs.train_idx      = 0; gs.train_hold = 0; gs.train_steps = 0
    gs.train_det      = ""; gs.train_conf = 0.0
    gs.train_buf      = deque(maxlen=SEQ_LEN)
    gs.train_score    = 0
    gs.train_scores   = []
    gs.train_finished = False
    gs.train_validated= False
    gs.train_letter_t = time.time()


def _reset_train_frame(gs: GS):
    gs.train_hold = 0; gs.train_steps = 0
    gs.train_det = ""; gs.train_conf = 0.0


def _restart_song(gs: GS):
    t = time.time()
    gs.song_idx        = 0
    gs.song_score      = 0
    gs.song_wrong      = []
    gs.song_history    = []
    gs.song_spoken     = -1
    gs.song_best_pred  = ""
    gs.song_best_conf  = 0.0
    gs.song_pred       = ""
    gs.song_conf       = 0.0
    gs.song_buf        = deque(maxlen=SEQ_LEN)
    gs.song_start_time = t
    if _catalog and gs.song_catalog_idx < len(_catalog):
        lyrics = _catalog[gs.song_catalog_idx].get("lyrics", [])
        has_ts = bool(lyrics and "start" in lyrics[0])
        gs.song_phase = "waiting" if has_ts else "detect"
    else:
        gs.song_phase = "detect"
    gs.song_pt = t
