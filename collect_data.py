import os
import csv
import time
import argparse
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp


HEADER = [
    "label",
]
for i in range(21):
    HEADER += [f"x{i}", f"y{i}", f"z{i}"]


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def write_header_if_needed(csv_path: str):
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)


def flatten_landmarks(landmarks):
    # landmarks: list of 21 NormalizedLandmark with x,y,z in [0..1] for x,y, relative for z
    vals = []
    for lm in landmarks:
        vals.extend([lm.x, lm.y, lm.z])
    return vals


def main():
    parser = argparse.ArgumentParser(description="Collect MediaPipe Hands landmarks to CSV.")
    parser.add_argument("--label", required=True, help="Gesture label, e.g., Hello/Thanks/A/Yes/No")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to capture")
    parser.add_argument("--output", default="data/landmarks.csv", help="CSV output path")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--delay", type=float, default=0.15, help="Delay between auto-captures (sec)")
    parser.add_argument("--manual", action="store_true", help="Manual capture mode: press 'c' to capture")
    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.output) or ".")
    write_header_if_needed(args.output)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    captured = 0
    last_time = 0.0

    print("Controls: press 'q' to quit. In manual mode, press 'c' to capture.")

    try:
        with open(args.output, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            while captured < args.samples:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read from camera")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                h, w, _ = frame.shape
                status_text = f"Label: {args.label}  Captured: {captured}/{args.samples}"

                if result.multi_hand_landmarks:
                    for hand_landmarks in result.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )
                        lm_vals = flatten_landmarks(hand_landmarks.landmark)

                        should_capture = False
                        if args.manual:
                            # wait for key 'c'
                            key = cv2.waitKey(1) & 0xFF
                            if key == ord('c'):
                                should_capture = True
                            elif key == ord('q'):
                                raise KeyboardInterrupt
                        else:
                            now = time.time()
                            if now - last_time >= args.delay:
                                should_capture = True
                                last_time = now

                        if should_capture:
                            if len(lm_vals) == 63:
                                row = [args.label] + lm_vals
                                writer.writerow(row)
                                captured += 1
                                status_text = status_text + "  SAVED"
                            else:
                                status_text = status_text + "  (incomplete landmarks)"
                        break  # only first detected hand
                else:
                    status_text += "  (no hand)"

                cv2.putText(
                    frame,
                    status_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Collect Data - MediaPipe Hands", frame)

                if not args.manual:
                    # need to poll for quit key
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break

            print(f"Done. Captured {captured} samples for label '{args.label}'.")
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()


if __name__ == "__main__":
    main()
