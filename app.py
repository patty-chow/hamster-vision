"""Live demo: gesture/expression -> reaction image, with switchable modes.

Modes (toggle with 't'):
  * memes   - hand gesture  -> meme image
  * hamster - facial expression (Face Mesh overlay) -> hamster image

Predictions are smoothed over recent frames (deque + Counter majority vote) so
the label and image don't flicker. A yellow "Prediction:" label is drawn over the
camera feed, just like the original.

Run:
    python train.py memes      # record hand gestures
    python train.py hamster    # record facial expressions
    python app.py              # live demo  (t = switch mode, q = quit)
"""

import os
from collections import Counter, deque

import cv2
import numpy as np

import config
from features import (
    draw_overlay,
    extract_features,
    first_landmarks,
    init_detector,
    load_dataset,
)


class KNN:
    """Tiny Euclidean KNN over stored landmark feature vectors."""

    def __init__(self, X, y, k=config.K):
        self.X = X
        self.y = y
        self.k = min(k, len(X))

    def predict(self, feat):
        """Return (label_index, mean_distance_of_k_nearest)."""
        dists = np.linalg.norm(self.X - feat, axis=1)
        idx = np.argpartition(dists, self.k - 1)[: self.k]
        label = int(Counter(self.y[idx].tolist()).most_common(1)[0][0])
        return label, float(np.mean(dists[idx]))


class ModeRuntime:
    """Everything needed to run one mode: detector, classifier, images."""

    def __init__(self, name):
        self.name = name
        cfg = config.MODES[name]
        self.modality = cfg["modality"]
        self.classes = cfg["classes"]
        self.threshold = config.DIST_THRESHOLD[self.modality]
        self.recent = deque(maxlen=config.SMOOTH_WINDOW)
        self.images = load_images(cfg["images"])

        # Overlays to draw (the classifying modality plus any cosmetic ones, e.g.
        # the face mesh in meme mode). One detector per distinct modality.
        self.overlays = cfg.get("overlays", [self.modality])
        modalities = list(dict.fromkeys([self.modality, *self.overlays]))
        self.detectors = {m: init_detector(m) for m in modalities}

        X, y = load_dataset(cfg["data_file"])
        self.knn = KNN(X, y) if X is not None else None
        self.data_file = cfg["data_file"]

    def step(self, frame, draw_overlays=True):
        """Process one BGR frame; return the smoothed label string.

        ``draw_overlays`` controls only the cosmetic landmark mesh -- it has no
        effect on the prediction, which reads the raw landmarks regardless.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = {m: det.process(rgb) for m, det in self.detectors.items()}
        if draw_overlays:
            for m in self.overlays:
                draw_overlay(m, frame, results[m])

        label = "none"
        if self.knn is not None:
            lms = first_landmarks(self.modality, results[self.modality])
            feat = extract_features(self.modality, lms) if lms is not None else None
            if feat is not None:
                cls, dist = self.knn.predict(feat)
                self.recent.append(self.classes[cls] if dist <= self.threshold else "none")
            else:
                self.recent.append("none")
            if self.recent:
                label = Counter(self.recent).most_common(1)[0][0]
        return label

    def close(self):
        for det in self.detectors.values():
            det.close()


def load_images(image_map):
    cache = {}
    for label, path in image_map.items():
        img = cv2.imread(path) if os.path.exists(path) else None
        if img is None:
            img = np.full((400, 400, 3), 40, dtype=np.uint8)
            cv2.putText(img, label, (20, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
        cache[label] = img
    return cache


def fit_height(img, height):
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(w * height / h)), height))


def main():
    mode_names = list(config.MODES)
    idx = mode_names.index(config.DEFAULT_MODE)
    runtime = ModeRuntime(mode_names[idx])

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam (index 0).")

    show_mesh = False  # cosmetic landmark overlay; toggle with 'm'

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror
        label = runtime.step(frame, draw_overlays=show_mesh)

        left = fit_height(frame, config.PANEL_HEIGHT)
        cv2.putText(left, f"Prediction: {label}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        cv2.putText(left, f"mode: {runtime.name}  (t=switch m=mesh q=quit)",
                    (20, config.PANEL_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        if runtime.knn is None:
            right = np.full((config.PANEL_HEIGHT, config.PANEL_HEIGHT, 3), 40, np.uint8)
            cv2.putText(right, "No training data.", (20, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            cv2.putText(right, f"run: python train.py {runtime.name}", (20, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        else:
            right = fit_height(runtime.images.get(label, runtime.images["none"]),
                               config.PANEL_HEIGHT)

        cv2.imshow("hamster-vision", np.hstack([left, right]))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            show_mesh = not show_mesh
        if key == ord("t"):
            runtime.close()
            idx = (idx + 1) % len(mode_names)
            runtime = ModeRuntime(mode_names[idx])

    cap.release()
    cv2.destroyAllWindows()
    runtime.close()


if __name__ == "__main__":
    main()
