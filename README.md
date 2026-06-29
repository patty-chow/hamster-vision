# hamster-vision

A webcam toy (the Instagram trend): MediaPipe reads your **hand gestures** or **facial
expressions**, a tiny trained classifier predicts what you're doing, and a matching
reaction image appears next to the camera with a yellow `Prediction:` label.

Two switchable **modes**:

| mode | input | overlay | reaction images |
|------|-------|---------|-----------------|
| `memes` | hand gesture | hand skeleton + face mesh | meme images |
| `hamster` | facial expression | face mesh | hamster images |

In `memes` mode the face mesh is drawn purely as a cosmetic overlay (both the hand
skeleton and the green face mesh show at once); only the hand gesture drives the
prediction. Each mode's overlays are configurable via the `overlays` list in `config.py`.

## How it works

```
webcam (OpenCV) -> landmarks (MediaPipe Hands / Face Mesh) -> normalized feature vector
                -> KNN classifier -> deque/Counter smoothing -> reaction image
```

- **MediaPipe Hands** tracks 21 hand landmarks; **Face Mesh** tracks the face and draws
  the green overlay.
- `features.py` normalizes landmarks so position/distance/head-size don't matter — hands
  are wrist-centered and span-scaled; faces are nose-centered and scaled by eye distance,
  using a curated set of mouth/eye/eyebrow points (`config.FACE_KEYPOINTS`).
- A small **KNN** classifies; predictions are smoothed over the last few frames with
  `collections.deque` + `Counter` (majority vote) so they don't flicker.

## Setup

```bash
pip install -r requirements.txt
```

## 1. Record your samples (per mode)

```bash
python train.py memes      # hand gestures  -> data/hand_gestures.npz
python train.py hamster    # facial expressions -> data/face_expressions.npz
```

In the webcam window:

| key | action |
|-----|--------|
| `c` | capture the current frame for the highlighted class |
| `n` / `p` | next / previous class |
| `u` | undo last captured sample |
| `s` | save |
| `q` | save & quit |

Capture ~30+ varied samples per class. For `hamster`, hold each expression
(neutral / smile / surprise / sad) while you press `c`.

## 2. Run the live demo

```bash
python app.py
```

- `t` — switch mode (memes ↔ hamster)
- `q` — quit

If a mode has no training data yet, the demo shows a "run `python train.py <mode>`"
hint instead of crashing — you can still toggle to the other mode.

## Customizing

Everything is configured in **`config.py`** via the `MODES` dict. Each mode declares its
`modality` (`hand` or `face`), its `classes`, an `images` map, and a `data_file`.

- **Swap the pictures:** replace the placeholders in `images/memes/` and
  `images/hamster/` with your own (keep the filenames, or edit the `images` map).
- **Add a class:** add it to a mode's `classes` and `images`, then re-run `train.py` for
  that mode to record samples.
- **Add a whole new theme:** add another entry to `MODES`; `train.py` and `app.py` pick
  it up automatically and it joins the `t` toggle cycle.

## Notes

- Needs a webcam and a display; it won't run headless.
- KNN means recording samples *is* the training — re-run `train.py` anytime to add data.
