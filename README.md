# Real-time Sign Language → Text + Speech

This project provides an end-to-end pipeline:
- Collect hand landmarks with MediaPipe (Python)
- Train a PyTorch MLP to classify gestures
- Export to ONNX for web inference
- Run a browser demo with ONNX Runtime Web that predicts and speaks the recognized gesture

## Project Structure

- `collect_data.py` — capture 21-hand-landmark (x,y,z) samples to a CSV
- `train_model.py` — train a PyTorch MLP on 63 features, export `model/model.onnx` and `model/labels.json`
- `data/landmarks.csv` — dataset you build (~200 samples per class recommended)
- `model/` — contains `model.onnx` and `labels.json` for the frontend
- `index.html`, `app.js`, `style.css` — front-end demo (no backend) using ONNX Runtime Web
- `requirements.txt` — Python dependencies

## 1) Setup

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

## 2) Collect Dataset

Capture about ~200 samples per class. Examples: Hello, Thanks, Yes, No, A–Z.

```bash
# Example: collect 200 samples for label "Hello"
python collect_data.py --label Hello --samples 200 --output data/landmarks.csv

# For manual capture (press 'c' to record a sample)
python collect_data.py --label A --samples 200 --output data/landmarks.csv --manual
```

Tips:
- Ensure only one hand in view (the script records the first detected hand).
- Maintain consistent hand orientation per label to help the model.

## 3) Train Model (PyTorch → ONNX)

```bash
python train_model.py --csv data/landmarks.csv --epochs 30 --onnx-out model/model.onnx --labels-out model/labels.json
```

This will:
- Train for the requested epochs with validation split
- Export ONNX model to `model/model.onnx`
- Export label list to `model/labels.json`

## 4) Frontend Model Format

The browser uses ONNX Runtime Web. Ensure that `model/` contains:
- `model.onnx`
- `labels.json` (already created by the training step)

## 5) Run the Frontend

Just open `index.html` in a modern browser (Chrome/Edge). If camera access is blocked when opening from file://, serve locally:

```bash
# Quick Python HTTP server
python -m http.server 8000
# Then open http://localhost:8000/
```

The right panel shows the predicted label and speaks it using the Web Speech API. Change speech language with the dropdown.

## Stretch Goals

- Multi-word/phrase support by collecting phrase-level labels ("How are you", etc.)
- Toggle language (English/Hindi) via dropdown mapping labels to localized strings
- UI to record custom gestures and re-train (client-side or server-assisted)

## Notes

- Features are raw normalized landmarks (x,y in [0,1], z is relative). You can improve by normalizing relative to wrist, scaling, or adding temporal context.
- For alphabet recognition, consider collecting more varied samples and augmentations.
