"""
data/song_bohemian.py — Paroles et signes pour Bohemian Rhapsody (Queen)

Modèle : asl_words_model.pkl
Séquence : 30 frames
"""

SONG_LYRICS = [
    {"text": "Is this the real life?",             "sign": "REAL"},
    {"text": "Is this just fantasy?",              "sign": "DREAM"},
    {"text": "Caught in a landslide",              "sign": "STUCK"},
    {"text": "No escape from reality",             "sign": "ESCAPE"},
    {"text": "Open your eyes",                     "sign": "LOOK"},
    {"text": "Look up to the skies",               "sign": "LOOK"},
    {"text": "I'm just a poor boy",                "sign": "POOR"},
    {"text": "I need no sympathy",                 "sign": "PITY"},
    {"text": "Easy come, easy go",                 "sign": "HAPPEN"},
    {"text": "Little high, little low",            "sign": "SOMETIMES"},
    {"text": "Anyway the wind blows",              "sign": "WHATEVER"},
    {"text": "Doesn't really matter to me",        "sign": "DON'T-MATTER"},
    {"text": "Mama,",                              "sign": "MOTHER"},
    {"text": "just killed a man",                  "sign": "KILL-HIM"},
    {"text": "Put a gun against his head",         "sign": "PAIN"},
    {"text": "now he's dead",                      "sign": "DEATH"},
    {"text": "Mama, life had just begun",          "sign": "LIFE"},
    {"text": "But now I've gone",                  "sign": "LEAVE"},
    {"text": "and thrown it all away",             "sign": "RUIN"},
    {"text": "Mama, ooh",                          "sign": "MOTHER"},
    {"text": "Didn't mean to make you cry",        "sign": "CRY"},
    {"text": "If I'm not back again tomorrow",     "sign": "CONTINUE"},
    {"text": "Carry on, carry on",                 "sign": "CONTINUE"},
    {"text": "as if nothing really matters",       "sign": "DON'T-MATTER"},
]

SIGN_HINTS = {
    "REAL":         "Index from lips forward",
    "DREAM":        "Bent index from temple out",
    "STUCK":        "V-hand blocked under left",
    "ESCAPE":       "Index escapes from fist",
    "LOOK":         "V at eyes then forward",
    "POOR":         "Hand slides under left elbow",
    "PITY":         "Middle finger circles on chest",
    "HAPPEN":       "Two index fingers pivot down",
    "SOMETIMES":    "Index circles then S",
    "WHATEVER":     "Two W-hands spread apart",
    "DON'T-MATTER": "Flat hand waves dismissively",
    "MOTHER":       "Thumb taps chin",
    "KILL-HIM":     "Index slices under palm",
    "DEATH":        "Flat hand flips over",
    "LIFE":         "Two L-hands rise up torso",
    "LEAVE":        "Open hand sweeps outward",
    "RUIN":         "Two R-hands rub downward",
    "CRY":          "Index fingers trace tears on cheeks",
    "CONTINUE":     "Two thumbs slide forward",
    "PAIN":         "Both index fingers circle toward each other",
}

SONG_DETECT_SEC = 5.5
MODEL_FILE      = "models/asl_words_model.pkl"
SEQ_LEN         = 30
