"""
data/letters.py — Données statiques pour le mode Lettres ASL
"""

LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")

LETTER_HINTS = {
    "A": "Fist, thumb on side",
    "B": "4 fingers up, thumb folded",
    "C": "Curved C shape",
    "D": "Index up, others in circle",
    "E": "Fingers bent like a claw",
    "F": "Thumb-index circle, 3 up",
    "G": "Index+thumb horizontal",
    "H": "Index+middle horizontal",
    "I": "Pinky only",
    "K": "Index+middle V, thumb between",
    "L": "Index up + thumb out",
    "M": "Thumb under 3 fingers",
    "N": "Thumb under 2 fingers",
    "O": "All fingers in O shape",
    "P": "Index pointing down",
    "Q": "Index+thumb pointing down",
    "R": "Crossed index+middle",
    "S": "Fist, thumb over fingers",
    "T": "Thumb between index+middle",
    "U": "Index+middle together up",
    "V": "Index+middle V shape",
    "W": "3 fingers spread",
    "X": "Hooked index finger",
    "Y": "Thumb+pinky out",
}

LETTER_STEPS = {
    "A": ["Close 4 fingers into a fist", "Thumb rests on the side (not on top)", "No finger pointing up"],
    "B": ["4 fingers extended straight up", "Pressed together, palm forward", "Thumb folded across the palm"],
    "C": ["Curve all fingers into an arc", "Thumb curved facing fingers", "Open C shape on the side"],
    "D": ["Index finger up and straight", "Middle+ring+pinky form a circle", "Thumb joins the circle"],
    "E": ["All fingers bent toward the palm", "Thumb tucked under the fingers", "Hand looks like a closed claw"],
    "F": ["Thumb and index form a small circle", "3 other fingers extended upward", "Circle facing forward"],
    "G": ["Index points horizontally", "Thumb also horizontal, parallel", "Like pointing but sideways"],
    "H": ["Index and middle extended side by side", "Both pointing horizontally", "Other fingers and thumb folded"],
    "I": ["Only the pinky is raised", "All other fingers folded down", "Thumb folded too"],
    "K": ["Index and middle spread in a V", "Thumb placed between the two", "Like K shape, not a V"],
    "L": ["Index pointing straight up", "Thumb pointing out horizontally", "Makes a perfect L shape"],
    "M": ["Thumb under first 3 fingers", "Index+middle+ring folded over", "Pinky folded too"],
    "N": ["Thumb under index and middle only", "Only 2 fingers folded over", "Fewer fingers than M"],
    "O": ["All fingers curved inward", "Thumb and fingers meet at tips", "Forms an oval O"],
    "P": ["Like K but rotated downward", "Index points toward the floor", "Thumb horizontal, middle points down"],
    "Q": ["Index and thumb point downward", "Pinching gesture toward the floor", "Like G but pointing down"],
    "R": ["Index and middle crossed over each other", "Like crossing fingers for luck", "Other fingers folded"],
    "S": ["Closed fist", "Thumb placed over the folded fingers", "Different from A: thumb on top"],
    "T": ["Thumb pushed between index and middle", "Thumb visible sticking out", "Half-closed fist"],
    "U": ["Index and middle extended together", "Side by side pointing up", "Not spread apart like V"],
    "V": ["Index and middle in a V shape", "Spread like a peace sign", "Other fingers folded"],
    "W": ["Index+middle+ring extended", "Spread out like a fan of 3", "Makes a W shape"],
    "X": ["Index finger bent into a hook", "Other fingers folded", "Like beckoning someone"],
    "Y": ["Thumb out to the side", "Pinky extended downward", "Other 3 fingers folded - like a phone"],
}

LETTER_VIDEO = "https://www.youtube.com/watch?v=tkMg8g8vVUo"
