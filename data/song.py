"""
data/song.py — Catalogue de toutes les chansons disponibles

Pour ajouter une chanson :
  1. Créer data/song_<titre>.py avec SONG_LYRICS, SIGN_HINTS, SONG_DETECT_SEC, MODEL_FILE, SEQ_LEN
  2. L'importer ici et l'ajouter à SONG_CATALOG
  3. Placer le .mp3 dans music/ et le .pkl dans models/
"""

import data.song_bohemian      as _boh
import data.song_happybirthday as _hb
import data.song_oldmacdonald  as _om

SONG_CATALOG = [
    {
        "id":         "bohemian",
        "title":      "Bohemian Rhapsody",
        "artist":     "Queen",
        "emoji":      "🎸",
        "mp3":        "music/bohemian.mp3",
        "video":      "https://www.youtube.com/watch?v=tkMg8g8vVUo",
        "lyrics":     _boh.SONG_LYRICS,
        "hints":      _boh.SIGN_HINTS,
        "detect_sec": _boh.SONG_DETECT_SEC,
        "model_file": "models/asl_words_model.pkl",
        "seq_len":    30,
        "n_pose":     28,
    },
    {
        "id":         "happybirthday",
        "title":      "Happy Birthday",
        "artist":     "The Kiboomers",
        "emoji":      "🎂",
        "mp3":        "music/happy_birthday.mp3",
        "video":      "https://www.youtube.com/watch?v=90w2RegGf9w",
        "lyrics":     _hb.SONG_LYRICS,
        "hints":      _hb.SIGN_HINTS,
        "detect_sec": _hb.SONG_DETECT_SEC,
        "model_file": _hb.MODEL_FILE,
        "seq_len":    _hb.SEQ_LEN,
        "n_pose":     16,
    },
    {
        "id":         "oldmacdonald",
        "title":      "Old MacDonald",
        "artist":     "Traditional",
        "emoji":      "\U0001f404",
        "mp3":        "music/oldmacdonald.mp3",
        "video":      "https://www.youtube.com/watch?v=5_sfnQDr1-o",
        "lyrics":     _om.SONG_LYRICS,
        "hints":      _om.SIGN_HINTS,
        "detect_sec": _om.SONG_DETECT_SEC,
        "model_file": _om.MODEL_FILE,
        "seq_len":    12,
        "n_pose":     28,
    },
]
