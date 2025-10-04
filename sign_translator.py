import argparse
import os
import sys
import time
import threading
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import torch
import torch.nn as nn
import torch.optim as optim
import onnx
import pyttsx3
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# ----------------------------
# Model definition (PyTorch)
# ----------------------------
class MLP(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(63),
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),  # logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------
# MediaPipe helpers
# ----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def extract_landmarks(results) -> Optional[List[float]]:
    """Return flattened 63-length vector [x,y,z]*21 if a hand is present, else None.
    x,y are normalized to [0,1] by MediaPipe; z is relative depth.
    """
    if not results.multi_hand_landmarks:
        return None
    hand = results.multi_hand_landmarks[0]
    feats = []
    for lm in hand.landmark:
        feats.extend([lm.x, lm.y, lm.z])
    if len(feats) != 63:
        return None
    return feats


def draw_landmarks(image, results):
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )


# ----------------------------
# Rule-based demo (fallback)
# ----------------------------
# Very simple heuristics using normalized coordinates. This is illustrative only.
# - Open palm: fingertips farther from wrist
# - Fist: fingertips close to wrist
# - Thumb up: thumb tip significantly left/right of index MCP (for a rough proxy)
HAND_WRIST = 0
TIP_IDX = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips
INDEX_MCP = 5


def rule_based_classify(feats: List[float]) -> str:
    # feats -> reshape to 21x3
    pts = np.array(feats, dtype=np.float32).reshape(21, 3)
    wrist = pts[HAND_WRIST, :2]
    tip_pts = pts[TIP_IDX, :2]
    dists = np.linalg.norm(tip_pts - wrist, axis=1)
    mean_dist = float(np.mean(dists))

    # thresholds are rough; tune as needed
    if mean_dist > 0.25:
        return "Hello"  # open palm
    if mean_dist < 0.12:
        return "No"  # fist

    # crude thumbs up heuristic
    thumb_tip = pts[4, :2]
    index_mcp = pts[INDEX_MCP, :2]
    if abs(thumb_tip[0] - index_mcp[0]) > 0.08 and (thumb_tip[1] < wrist[1] - 0.05):
        return "Yes"

    return "Unknown"


# ----------------------------
# Text-to-Speech (pyttsx3)
# ----------------------------
class Speaker:
    def __init__(self, rate: Optional[int] = None):
        self.engine = pyttsx3.init()
        if rate is not None:
            self.engine.setProperty('rate', rate)
        self._lock = threading.Lock()
        self._last_text = None
        self._thread = None

    def speak_if_changed(self, text: str):
        if not text:
            return
        with self._lock:
            if text == self._last_text:
                return
            self._last_text = text
        # spawn a short-lived thread to avoid blocking camera loop
        t = threading.Thread(target=self._speak_blocking, args=(text,), daemon=True)
        t.start()
        self._thread = t

    def _speak_blocking(self, text: str):
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception:
            pass


# ----------------------------
# Data collection
# ----------------------------
DEFAULT_KEYMAP = {
    ord('h'): 'Hello',
    ord('y'): 'Yes',
    ord('n'): 'No',
}


def collect_data(output_csv: str = 'gesture_data.csv', keymap: Dict[int, str] = None, camera_index: int = 0):
    if keymap is None:
        keymap = DEFAULT_KEYMAP

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("✗ Could not open camera")
        return

    # Prepare CSV
    file_exists = os.path.exists(output_csv)
    df_cols = [f'f{i}' for i in range(63)] + ['label']
    if not file_exists:
        pd.DataFrame(columns=df_cols).to_csv(output_csv, index=False)

    print("[Data Collection] Press keys to label samples:")
    for k, v in keymap.items():
        print(f"  '{chr(k)}' -> {v}")
    print("Press 'q' to quit.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            draw_landmarks(frame, results)
            feats = extract_landmarks(results)

            # UI overlay
            y0 = 30
            for k, v in keymap.items():
                cv2.putText(frame, f"Press '{chr(k)}' for {v}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                y0 += 24

            cv2.imshow('Collect Data', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            if feats is not None and key in keymap:
                label = keymap[key]
                row = {**{f'f{i}': feats[i] for i in range(63)}, 'label': label}
                pd.DataFrame([row], columns=df_cols).to_csv(output_csv, mode='a', index=False, header=False)
                cv2.putText(frame, f"Saved: {label}", (10, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cap.release()
    cv2.destroyAllWindows()
    print(f"✓ Saved data to {output_csv}")


# ----------------------------
# Training
# ----------------------------

def load_dataset(csv_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(csv_path)
    if 'label' not in df.columns:
        raise ValueError("CSV must have a 'label' column")
    feature_cols = [c for c in df.columns if c != 'label']
    X = df[feature_cols].values.astype(np.float32)
    y_text = df['label'].astype(str).values

    le = LabelEncoder()
    y = le.fit_transform(y_text)
    class_names = le.classes_.tolist()
    return X, y, class_names


def train_model(csv: str = 'gesture_data.csv', epochs: int = 30, batch_size: int = 32,
                out_pth: str = 'gesture_model.pth', out_onnx: str = 'gesture_model.onnx'):
    X, y, class_names = load_dataset(csv)

    # Show class distribution
    unique, counts = np.unique(y, return_counts=True)
    dist = {class_names[i]: int(c) for i, c in zip(unique, counts)}
    print(f"Class distribution: {dist}")

    use_stratify = True
    if len(unique) < 2 or np.any(counts < 2):
        use_stratify = False
        print("Warning: Not enough samples per class for stratified split. Training on full data; skipping validation.")

    if use_stratify:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train, y_train = X, y
        X_val, y_val = X[:0], y[:0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MLP(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train.astype(np.int64))
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val.astype(np.int64))

    def batches(Xt, yt, bs):
        for i in range(0, len(Xt), bs):
            yield Xt[i:i+bs], yt[i:i+bs]

    best_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in batches(X_train_t, y_train_t, batch_size):
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # Validation (optional)
        if len(X_val_t) > 0:
            model.eval()
            with torch.no_grad():
                logits_val = model(X_val_t.to(device))
                val_loss = criterion(logits_val, y_val_t.to(device)).item()
                preds = logits_val.argmax(dim=1).cpu()
                val_acc = float((preds == y_val_t).float().mean().item())
            print(f"Epoch {epoch}/{epochs} - train_loss={np.mean(train_losses):.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            print(f"Epoch {epoch}/{epochs} - train_loss={np.mean(train_losses):.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Save PyTorch checkpoint
    torch.save(model.state_dict(), out_pth)
    print(f"✓ Saved PyTorch model: {out_pth}")

    # Export ONNX
    dummy = torch.zeros(1, 63, dtype=torch.float32).to(device)
    torch.onnx.export(
        model, dummy, out_onnx,
        input_names=['input'], output_names=['output'],
        opset_version=13, dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
    )
    onnx_model = onnx.load(out_onnx)
    onnx.checker.check_model(onnx_model)
    print(f"✓ Exported ONNX model: {out_onnx}")


# ----------------------------
# Inference (run loop)
# ----------------------------

def load_trained_model(pth_path: str, num_classes: int) -> Optional[MLP]:
    if not os.path.exists(pth_path):
        return None
    try:
        model = MLP(num_classes=num_classes)
        state = torch.load(pth_path, map_location='cpu')
        model.load_state_dict(state)
        model.eval()
        return model
    except Exception as e:
        print(f"! Failed to load model {pth_path}: {e}")
        return None


def classify(feats: List[float], model: Optional[MLP], class_names: Optional[List[str]]) -> str:
    if model is None or not class_names:
        return rule_based_classify(feats)
    with torch.no_grad():
        x = torch.tensor(feats, dtype=torch.float32).view(1, -1)
        logits = model(x)
        idx = int(torch.argmax(logits, dim=1).item())
        if 0 <= idx < len(class_names):
            return class_names[idx]
        return "Unknown"


def run(camera_index: int = 0, pth_path: str = 'gesture_model.pth', labels: Optional[List[str]] = None,
        tts_rate: Optional[int] = None):
    # If labels are not provided, use default in rule-based fallback
    class_names = labels if labels else ["Hello", "Yes", "No", "Unknown"]

    model = load_trained_model(pth_path, num_classes=len(class_names))
    if model is None:
        print("Using rule-based fallback (no trained model found).")

    speaker = Speaker(rate=tts_rate)
    last_label = None

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("✗ Could not open camera")
        return

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Flip for selfie view
            frame = cv2.flip(frame, 1)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            draw_landmarks(frame, results)
            feats = extract_landmarks(results)

            label = "Place hand in view"
            if feats is not None:
                label = classify(feats, model, class_names)

            # Show label on frame
            cv2.putText(frame, f"Gesture: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 220, 50), 2)

            # Speak on change
            if feats is not None and label != last_label and label not in ("Unknown", "Place hand in view"):
                speaker.speak_if_changed(label)
                last_label = label

            cv2.imshow('Sign Translator (q to quit)', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------------
# CLI
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description='Sign Language → Text + Speech (MediaPipe + PyTorch + ONNX + pyttsx3)')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_collect = sub.add_parser('collect', help='Collect landmark data to CSV')
    p_collect.add_argument('--out', default='gesture_data.csv', help='Output CSV path')
    p_collect.add_argument('--camera', type=int, default=0, help='Camera index')

    p_train = sub.add_parser('train', help='Train PyTorch model and export ONNX')
    p_train.add_argument('--csv', default='gesture_data.csv', help='Input CSV path')
    p_train.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    p_train.add_argument('--batch', type=int, default=32, help='Batch size')
    p_train.add_argument('--pth', default='gesture_model.pth', help='Output .pth path')
    p_train.add_argument('--onnx', default='gesture_model.onnx', help='Output .onnx path')

    p_run = sub.add_parser('run', help='Run live sign translator')
    p_run.add_argument('--camera', type=int, default=0, help='Camera index')
    p_run.add_argument('--pth', default='gesture_model.pth', help='Path to trained .pth (optional)')
    p_run.add_argument('--rate', type=int, default=None, help='pyttsx3 speech rate')

    args = parser.parse_args()

    if args.cmd == 'collect':
        collect_data(output_csv=args.out, camera_index=args.camera)
    elif args.cmd == 'train':
        train_model(csv=args.csv, epochs=args.epochs, batch_size=args.batch, out_pth=args.pth, out_onnx=args.onnx)
    elif args.cmd == 'run':
        run(camera_index=args.camera, pth_path=args.pth, tts_rate=args.rate)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
