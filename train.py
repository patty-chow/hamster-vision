"""Record samples to train a mode's classifier (hand gestures or face expressions).

Usage:
    python train.py [mode]      # mode = memes (hand) | hamster (face); default: memes

Controls (focus the webcam window):
    c  - capture the current frame for the highlighted class
    n  - next class
    p  - previous class
    u  - undo the last captured sample
    s  - save samples
    q  - save and quit

Aim for ~30+ varied samples per class (vary angle, distance, position).
"""

import os
import sys

import cv2
import numpy as np

import config
from app import fit_height, load_images
from features import (
    draw_overlay,
    extract_features,
    first_landmarks,
    init_detector,
    load_dataset,
)


def main():
    mode_name = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_MODE
    if mode_name not in config.MODES:
        raise SystemExit(
            f"Unknown mode '{mode_name}'. Choose from: {', '.join(config.MODES)}"
        )
    mode = config.MODES[mode_name]
    modality = mode["modality"]
    classes = mode["classes"]
    data_file = mode["data_file"]
    images = load_images(mode["images"])  # target image to replicate per class

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam (index 0).")
    detector = init_detector(modality)

    # Continue from any existing dataset so you can add samples incrementally.
    X, y = load_dataset(data_file)
    samples = list(X) if X is not None else []
    labels = list(y) if y is not None else []
    current = 0

    print(f"Recording mode '{mode_name}' ({modality}). "
          f"c=capture n/p=switch class u=undo s=save q=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror, like a selfie cam
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)
        draw_overlay(modality, frame, results)

        lms = first_landmarks(modality, results)
        feat = extract_features(modality, lms) if lms is not None else None

        count = labels.count(current)
        cv2.putText(frame, f"[{mode_name}] {classes[current]}  ({count} samples)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        detected = feat is not None
        cv2.putText(frame, f"{modality}: {'YES' if detected else '--'}",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if detected else (0, 0, 255), 2)
        cv2.putText(frame, "c=capture n=next p=prev u=undo s=save q=quit",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Side-by-side: webcam (left) and the target image to replicate (right).
        target = fit_height(images.get(classes[current], images["none"]),
                            frame.shape[0])
        cv2.putText(target, f"target: {classes[current]}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(f"train [{mode_name}]", np.hstack([frame, target]))
        key = cv2.waitKey(1) & 0xFF

        if key == ord("c") and feat is not None:
            samples.append(feat)
            labels.append(current)
            print(f"captured {classes[current]} -> {labels.count(current)} total")
        elif key == ord("n"):
            current = (current + 1) % len(classes)
        elif key == ord("p"):
            current = (current - 1) % len(classes)
        elif key == ord("u") and samples:
            removed = labels.pop()
            samples.pop()
            print(f"undo: removed a {classes[removed]} sample")
        elif key == ord("s"):
            save(data_file, classes, samples, labels)
        elif key == ord("q"):
            break

    save(data_file, classes, samples, labels)
    cap.release()
    cv2.destroyAllWindows()
    detector.close()


def save(data_file, classes, samples, labels):
    if not samples:
        print("nothing to save yet.")
        return
    os.makedirs(os.path.dirname(data_file) or ".", exist_ok=True)
    X = np.array(samples, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    np.savez(data_file, X=X, y=y)
    summary = ", ".join(f"{classes[i]}={int((y == i).sum())}" for i in range(len(classes)))
    print(f"saved {len(y)} samples to {data_file}  [{summary}]")


if __name__ == "__main__":
    main()
