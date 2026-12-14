"""
data/words.py — Données statiques pour le mode Mots ASL
"""

# Mots du mode Learn Words — uniquement Happy Birthday + Old MacDonald
WORDS = [
    "HAPPY", "BIRTHDAY", "TO_YOU", "HAPPY_BIRTHDAY_FULL",
    "COW", "FARM", "PIG", "DUCK", "HORSE",
    "LAMB", "LAMA", "OLD MacDonald", "A", "I", "O",
]

WORDS_BIRTHDAY = ["HAPPY", "BIRTHDAY", "TO_YOU", "HAPPY_BIRTHDAY_FULL"]
WORDS_OLDMAC   = ["COW", "FARM", "PIG", "DUCK", "HORSE",
                  "LAMB", "LAMA", "OLD MacDonald", "A", "I", "O"]

# Catalogue des sous-modes mots
WORD_MODES = [
    {
        "id":       "default",
        "title":    "ASL Words",
        "emoji":    "🤟",
        "words":    WORDS,
        "model":    "models/asl_words_model.pkl",
        "seq_len":  30,
        "n_pose":   28,
    },
    {
        "id":       "happybirthday",
        "title":    "Happy Birthday",
        "emoji":    "🎂",
        "words":    WORDS_BIRTHDAY,
        "model":    "models/asl_happy_birthday_model.pkl",
        "seq_len":  45,
        "n_pose":   16,
    },
    {
        "id":       "oldmacdonald",
        "title":    "Old MacDonald",
        "emoji":    "🐄",
        "words":    WORDS_OLDMAC,
        "model":    "models/oldmacdonald_model.pkl",
        "seq_len":  30,
        "n_pose":   28,
    },
]

WORD_HINTS = {
    "DREAM":         "Bent index from temple out",
    "ESCAPE":        "Index escapes from fist",
    "LOOK":          "V at eyes then forward",
    "REAL":          "Index from lips forward",
    "LIFE":          "Two L-hands rise up torso",
    "DEATH":         "Flat hand flips over",
    "LOVE-ME":       "Arms crossed on chest",
    "MOTHER":        "Thumb taps chin twice",
    "CRY":           "Index traces tears on cheeks",
    "CONTINUE":      "Two thumbs slide forward",
    "PAIN":          "Index fingers circle toward each other",
    "POOR":          "Hand slides under left elbow",
    "PITY":          "Middle finger circles on chest",
    "HAPPEN":        "Two index fingers pivot down",
    "SOMETIMES":     "Index circles then S",
    "WHATEVER":      "Two W-hands spread apart",
    "DON'T-MATTER":  "Flat hand waves dismissively",
    "LEAVE":         "Open hand sweeps outward",
    "STUCK":         "V-hand blocked under left",
    "AFRAID":        "Both hands shake at chest",
    "ACCEPT":        "Both hands pull toward chest",
    "ALL":           "One hand circles the other",
    "ALLOW":         "Flat hands open forward",
    "SAD":           "Both hands slide down face",
    "NO":            "Index+middle snap to thumb",
    "NONE":          "Both O-hands move outward",
    "GOODBYE":       "Open hand waves",
    "LATE":          "Flat hand bends down at wrist",
    "TRUTH":         "Index slides along chin",
    "GOD":           "B-hand sweeps up and forward",
}

WORD_STEPS = {
    "DREAM":        ["Bent index finger at temple", "Move hand outward", "Like a thought floating away"],
    "ESCAPE":       ["Index finger inside fist", "Pull index out quickly", "Like escaping from a trap"],
    "LOOK":         ["V-shape at eyes", "Point forward", "Like directing your gaze"],
    "REAL":         ["Index at lips", "Move forward", "Truth coming from the mouth"],
    "LIFE":         ["Both hands in L-shape", "Rise up along the torso", "Energy rising upward"],
    "DEATH":        ["One hand flat, palm up", "Flip it over", "Turning over = end of life"],
    "LOVE-ME":      ["Cross arms on chest", "Point to yourself", "Hug yourself"],
    "MOTHER":       ["Thumb at chin", "Tap twice", "Female sign at chin"],
    "CRY":          ["Both index fingers at eyes", "Trace tears down cheeks", "Tears falling"],
    "CONTINUE":     ["Both thumbs pointing forward", "Slide forward together", "Keep going"],
    "PAIN":         ["Both index fingers pointing", "Circle toward each other", "Like two things hurting"],
    "POOR":         ["One hand at elbow", "Slide other hand under", "Like worn-out clothes"],
    "PITY":         ["Middle finger on chest", "Circle in place", "Feeling sorry"],
    "HAPPEN":       ["Both index fingers up", "Pivot down together", "Something occurring"],
    "SOMETIMES":    ["Index finger circles", "Then forms S shape", "Occasional action"],
    "WHATEVER":     ["Both W-hands up", "Spread apart", "Dismissive gesture"],
    "DON'T-MATTER": ["Flat hand up", "Wave dismissively", "It does not matter"],
    "LEAVE":        ["Open hand", "Sweep outward", "Going away"],
    "STUCK":        ["V-hand pointing forward", "Block with other hand", "Cannot move forward"],
    "AFRAID":       ["Both hands at chest", "Shake/tremble", "Fear in the body"],
    "ACCEPT":       ["Both open hands", "Pull toward chest", "Taking something in"],
    "ALL":          ["One hand circles the other", "Circular motion", "Everything included"],
    "ALLOW":        ["Both flat hands", "Open forward", "Permission granted"],
    "SAD":          ["Both hands at face", "Slide down slowly", "Sadness falling"],
    "NO":           ["Index and middle extended", "Snap to thumb", "Quick refusal"],
    "NONE":         ["Both O-hands", "Move outward apart", "Nothing exists"],
    "GOODBYE":      ["Open hand raised", "Wave side to side", "Farewell gesture"],
    "LATE":         ["Flat hand forward", "Bend wrist down", "Past the deadline"],
    "TRUTH":        ["Index at chin", "Slide forward", "Truth coming out"],
    "GOD":          ["B-hand at forehead", "Move up and forward", "Higher power above"],
}

# Liens vers recherche Google pour chaque mot ASL
WORD_VIDEO = {
    k: "https://www.google.com/search?q=ASL+sign+{}+language+des+signes&tbm=vid".format(
        k.replace("_", "+")
    )
    for k in WORDS
}
