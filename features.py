"""Modality helpers: detectors, feature extraction, and overlays.

Both hand-gesture and face-expression pipelines share the same engine (KNN +
temporal smoothing in app.py); only the detector and the feature vector differ.
The ``extract_features`` / ``draw_overlay`` dispatchers keep train.py and app.py
agnostic to which modality a mode uses.
"""

import math
import os

import numpy as np
import mediapipe as mp

import config

# MediaPipe solutions.
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #

def init_hands(detection_conf=0.6, tracking_conf=0.6):
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=detection_conf,
        min_tracking_confidence=tracking_conf,
    )


def init_face(detection_conf=0.6, tracking_conf=0.6):
    return mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=detection_conf,
        min_tracking_confidence=tracking_conf,
    )


def init_detector(modality):
    return init_hands() if modality == "hand" else init_face()


def first_landmarks(modality, results):
    """Return the first detected hand/face landmark set, or None."""
    if modality == "hand":
        lms = results.multi_hand_landmarks
    else:
        lms = results.multi_face_landmarks
    return lms[0] if lms else None


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #

def extract_hand_features(hand_landmarks):
    """21 hand landmarks -> position/scale-invariant 63-vector (or None).

    Wrist-centered, then scaled by the hand span so near/far hands match.
    """
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    if pts.shape != (21, 3):
        return None
    pts -= pts[0]  # wrist origin
    span = float(np.max(np.linalg.norm(pts, axis=1)))
    if span < 1e-6 or math.isnan(span):
        return None
    pts /= span
    return pts.flatten().astype(np.float32)


def extract_face_features(face_landmarks):
    """Face Mesh landmarks -> expression feature vector (or None).

    Uses only the curated expression-bearing keypoints, translated to the nose
    tip and scaled by the inter-eye-corner distance, so head size/position/
    distance don't matter -- only the relative shape of mouth/eyes/brows.
    """
    lm = face_landmarks.landmark
    n = len(lm)
    if n <= max(config.FACE_KEYPOINTS):
        return None

    all_pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    origin = all_pts[config.FACE_NOSE_TIP]
    scale = float(
        np.linalg.norm(all_pts[config.FACE_EYE_L] - all_pts[config.FACE_EYE_R])
    )
    if scale < 1e-6 or math.isnan(scale):
        return None

    pts = (all_pts[config.FACE_KEYPOINTS] - origin) / scale
    return pts.flatten().astype(np.float32)


def extract_features(modality, landmarks):
    if modality == "hand":
        return extract_hand_features(landmarks)
    return extract_face_features(landmarks)


# --------------------------------------------------------------------------- #
# Overlays
# --------------------------------------------------------------------------- #

def draw_hand(frame, results):
    if not results.multi_hand_landmarks:
        return
    for hand_landmarks in results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )


def draw_face(frame, results):
    if not results.multi_face_landmarks:
        return
    for face_landmarks in results.multi_face_landmarks:
        mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=mp_face.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style(),
        )
        mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=mp_face.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style(),
        )


def draw_overlay(modality, frame, results):
    if modality == "hand":
        draw_hand(frame, results)
    else:
        draw_face(frame, results)


# --------------------------------------------------------------------------- #
# Dataset I/O
# --------------------------------------------------------------------------- #

def load_dataset(path):
    """Load saved samples. Returns (X, y) or (None, None) if missing/empty."""
    if not os.path.exists(path):
        return None, None
    data = np.load(path)
    X = data["X"].astype(np.float32)
    if len(X) == 0:
        return None, None
    return X, data["y"].astype(np.int64)
