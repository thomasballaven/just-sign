"""
core/game_state.py — Etat du jeu + serialisation JSON
"""
import json
import time
from collections import deque
from dataclasses import dataclass, field

from data.letters import LETTER_HINTS, LETTER_STEPS, LETTER_VIDEO
from data.words   import WORD_HINTS, WORD_STEPS, WORD_VIDEO

SEQ_LEN = 30

@dataclass
class GS:
    screen:           str   = "menu"
    paused:           bool  = False
    mode:             str   = ""
    menu_sel:         int   = 0
    song_catalog_idx: int   = 0
    # Train
    train_mode:     str   = "letters"
    train_word_mode: int  = 0  # index dans WORD_MODES
    train_items:    list  = field(default_factory=list)
    train_idx:      int   = 0
    train_hold:      int   = 0
    train_steps:     int   = 0
    train_det:       str   = ""
    train_conf:      float = 0.0
    train_stars:     list  = field(default_factory=list)
    train_buf:       deque = field(default_factory=lambda: deque(maxlen=SEQ_LEN))
    train_validated:  bool  = False
    train_validate_t: float = 0.0
    # Systeme de score
    train_score:      int   = 0
    train_letter_t:   float = 0.0   # timestamp debut de la lettre courante
    train_scores:     list  = field(default_factory=list)  # score par lettre
    train_finished:   bool  = False
    # Song
    song_idx:        int   = 0
    song_score:      int   = 0
    song_phase:      str   = "waiting"  # waiting | detect | ok | miss | score
    song_pt:         float = 0.0        # timestamp debut phase courante
    song_start_time: float = 0.0        # timestamp demarrage de la chanson
    song_pred:       str   = ""
    song_conf:       float = 0.0
    song_best_pred:  str   = ""
    song_best_conf:  float = 0.0
    song_spoken:     int   = -1
    song_wrong:      list  = field(default_factory=list)
    song_history:    list  = field(default_factory=list)
    song_buf:        deque = field(default_factory=lambda: deque(maxlen=SEQ_LEN))
    song_frame_total: int  = 0   # frames totales pendant la fenetre
    song_frame_ok:    int  = 0   # frames ou le bon signe est detecte


import random as _random
_MSGS = ['PERFECT! 🔥','EXCELLENT! ✨','SUPER! 💫','AMAZING! 🌟','BRAVO! 🎉','GREAT! 👏','MAGNIFIQUE! 🦋','WOW! 🚀']
def _random_msg(): return _MSGS[_random.randint(0, len(_MSGS)-1)]

def build_state(gs: GS, cam_b64: str, catalog: list = None) -> str:
    state = {"screen": gs.screen, "cam": cam_b64}
    if   gs.screen == "menu":  state["menu"]  = _menu_payload(gs, catalog)
    elif gs.screen == "train": state["train"] = _train_payload(gs)
    elif gs.screen == "song":  state["song"]  = _song_payload(gs, catalog)
    return json.dumps(state)


def _menu_payload(gs, catalog):
    songs = []
    if catalog:
        for s in catalog:
            songs.append({"id": s["id"], "title": s["title"],
                          "artist": s["artist"], "emoji": s.get("emoji","♪"),
                          "total": len(s["lyrics"])})
    return {"sel": gs.menu_sel, "song_catalog_idx": gs.song_catalog_idx, "songs": songs}


def _train_payload(gs):
    item       = gs.train_items[gs.train_idx] if gs.train_items else ""
    is_letters = gs.train_mode == "letters"
    return {
        "mode": gs.train_mode, "word_mode": gs.train_word_mode, "item": item,
        "idx": gs.train_idx,   "total": len(gs.train_items),
        "hold": gs.train_hold, "hold_max": 60,
        "steps": LETTER_STEPS.get(item,[]) if is_letters else WORD_STEPS.get(item,[]),
        "steps_done": gs.train_steps,
        "hint": LETTER_HINTS.get(item,"") if is_letters else WORD_HINTS.get(item,""),
        "det": gs.train_det,   "conf": round(gs.train_conf*100),
        "correct": gs.train_det == item,
        "validated": gs.train_validated,
        "score": gs.train_score,
        "scores": gs.train_scores,
        "finished": gs.train_finished,
        "letter_elapsed": round(time.time() - gs.train_letter_t, 1),
        "stars": (gs.train_stars or [])[:gs.train_idx+1],
        "video_url": LETTER_VIDEO if is_letters else WORD_VIDEO.get(item,""),
        "paused": gs.paused,
    }


def _song_payload(gs, catalog):
    song   = catalog[gs.song_catalog_idx] if catalog and gs.song_catalog_idx < len(catalog) else {}
    lyrics = song.get("lyrics", [])
    hints  = song.get("hints", {})
    total  = len(lyrics)
    lyric  = lyrics[gs.song_idx] if gs.song_idx < total else {}
    sign   = lyric.get("sign", "")

    # Duree du signe courant (par signe ou fallback global)
    detect_sec = lyric.get("duration", song.get("detect_sec", 5.5))

    # Temps restant
    elapsed = time.time() - gs.song_pt
    rem = max(0.0, detect_sec - elapsed) if gs.song_phase == "detect" else 0.0

    next_text = lyrics[gs.song_idx+1]["text"] if gs.song_idx+1 < total else ""
    return {
        "idx": gs.song_idx,     "total": total,
        "score": gs.song_score, "phase": gs.song_phase,
        "lyric": lyric.get("text",""), "sign": sign,
        "hint": hints.get(sign,""),
        "rem": round(rem,1),    "detect_sec": detect_sec,
        "pred": gs.song_pred,   "conf": round(gs.song_conf*100),
        "correct": gs.song_pred == sign,
        "accuracy": int(gs.song_score/max(1,gs.song_idx+1)*100),
        "frame_pct": int(gs.song_frame_ok/max(1,gs.song_frame_total)*100),
        "wrong": gs.song_wrong, "paused": gs.paused,
        "validate_msg": _random_msg() if gs.song_phase == "ok" else "",
        "next_lyric": next_text,
        "song_title": song.get("title",""),
        "song_emoji": song.get("emoji","♪"),
        "has_timestamps": "start" in lyric,
    }
