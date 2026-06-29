"""Single source of truth for hamster-vision.

A "mode" bundles an input modality (hand or face), the list of classes its
classifier knows, the reaction images for each class, and where its training
samples live. Add a mode here and both train.py and app.py pick it up.
"""

# --------------------------------------------------------------------------- #
# Modes / themes
# --------------------------------------------------------------------------- #

MODES = {
    # Hand gesture -> meme image (the original behaviour).
    "memes": {
        "modality": "hand",
        # Draw both the hand skeleton and the face mesh (face is cosmetic here).
        "overlays": ["hand", "face"],
        "classes": ["fist", "open_palm", "thumbs_up", "peace", "point"],
        "images": {
            "fist": "images/memes/fist.png",
            "open_palm": "images/memes/open_palm.png",
            "thumbs_up": "images/memes/thumbs_up.png",
            "peace": "images/memes/peace.png",
            "point": "images/memes/point.png",
            "none": "images/memes/none.png",
        },
        "data_file": "data/hand_gestures.npz",
    },
    # Facial expression -> hamster image.
    "hamster": {
        "modality": "face",
        "overlays": ["face"],
        "classes": ["neutral", "smile", "big_smile", "surprise", "sad", "angry", "puckered_lips", "one_brow", "winky_face"],
        "images": {
            "neutral": "images/hamster/none.png",
            "smile": "images/hamster/smile.jpg",
            "big_smile": "images/hamster/wide_smile.png",
            "surprise": "images/hamster/eyes_wide.png",
            "sad": "images/hamster/shrug.jpg",
            "angry": "images/hamster/angry.jpg",
            "puckered_lips": "images/hamster/puckered_lips.jpg",
            "one_brow": "images/hamster/one_eyebrow_raised.png",
            "winky_face": "images/hamster/winky_face.jpg",
            "none": "images/hamster/none.png",
        },
        "data_file": "data/face_expressions.npz",
    },
}

DEFAULT_MODE = "memes"

# --------------------------------------------------------------------------- #
# Engine tuning
# --------------------------------------------------------------------------- #

SMOOTH_WINDOW = 8          # frames to majority-vote over (anti-flicker)
K = 5                      # KNN neighbours
HAND_DIST_THRESHOLD = 0.6  # max neighbour distance before "none" (hand)
FACE_DIST_THRESHOLD = 0.9  # max neighbour distance before "none" (face)
PANEL_HEIGHT = 480         # render height of the side-by-side canvas

# Per-modality distance thresholds, looked up by modality name.
DIST_THRESHOLD = {"hand": HAND_DIST_THRESHOLD, "face": FACE_DIST_THRESHOLD}

# --------------------------------------------------------------------------- #
# Face Mesh: the expression-bearing landmarks we actually classify on.
# Using a curated subset (mouth, eyes, eyebrows) keeps the signal strong and the
# feature vector small instead of feeding all 468 points.
# Reference points used for normalization:
FACE_NOSE_TIP = 1          # translate origin
FACE_EYE_L, FACE_EYE_R = 33, 263   # inter-eye-corner distance = scale

FACE_KEYPOINTS = [
    # outer + inner lips
    61, 291, 0, 17, 13, 14, 78, 308, 82, 312, 87, 317,
    # eyes (upper/lower lids + corners)
    159, 145, 33, 133, 386, 374, 362, 263,
    # eyebrows
    105, 334, 70, 300, 107, 336,
    # nose bridge / cheeks for reference
    1, 2, 234, 454,
]
