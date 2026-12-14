"""
data/song_happybirthday.py
Timestamps définis manuellement par l'utilisateur.
"""

SONG_LYRICS = [
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 7.0,  "duration": 2.0},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 10.0, "duration": 4.0},
    {"text": "Happy",               "sign": "HAPPY",               "start": 14.0, "duration": 1.184},
    {"text": "Birthday",            "sign": "BIRTHDAY",            "start": 15.2, "duration": 1.5},
    {"text": "Happy",               "sign": "HAPPY",               "start": 14.0, "duration": 1.184},
    {"text": "Birthday",            "sign": "BIRTHDAY",            "start": 15.2, "duration": 1.5},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 18.0, "duration": 3.0},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 22.0, "duration": 3.0},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 25.0, "duration": 3.0},
    {"text": "Happy",               "sign": "HAPPY",               "start": 29.0, "duration": 1.184},
    {"text": "Birthday",            "sign": "BIRTHDAY",            "start": 30.2, "duration": 1.5},
    {"text": "Happy",               "sign": "HAPPY",               "start": 31.7, "duration": 1.0},
    {"text": "Birthday",            "sign": "BIRTHDAY",            "start": 32.7, "duration": 1.5},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 34.3, "duration": 3.0},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 36.0, "duration": 4.0},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 40.0, "duration": 4.0},
    {"text": "Happy",               "sign": "HAPPY",               "start": 43.0, "duration": 1.184},
    {"text": "Birthday",            "sign": "BIRTHDAY",            "start": 44.2, "duration": 1.5},
    {"text": "Happy",               "sign": "HAPPY",               "start": 45.5, "duration": 0.7},
    {"text": "Birthday",            "sign": "BIRTHDAY",            "start": 46.2, "duration": 1.5},
    {"text": "Happy Birthday",      "sign": "HAPPY_BIRTHDAY_FULL", "start": 49.0, "duration": 4.0},
]

SIGN_HINTS = {
    "HAPPY":               "Flat hands brush upward on chest twice",
    "BIRTHDAY":            "Middle finger taps elbow then chest",
    "TO_YOU":              "Point index finger toward the other person",
    "HAPPY_BIRTHDAY_FULL": "HAPPY then BIRTHDAY in one smooth motion",
}

SONG_DETECT_SEC = 0.8
MODEL_FILE = "models/asl_happy_birthday_model.pkl"
SEQ_LEN    = 6
