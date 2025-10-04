import os
import json
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim


def load_dataset(csv_path: str):
    df = pd.read_csv(csv_path)
    if 'label' not in df.columns:
        raise ValueError("CSV must have a 'label' column")

    feature_cols = [c for c in df.columns if c != 'label']
    X = df[feature_cols].values.astype(np.float32)
    y_text = df['label'].astype(str).values
    return X, y_text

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


def accuracy(pred_probs: torch.Tensor, targets: torch.Tensor) -> float:
    preds = pred_probs.argmax(dim=1)
    return (preds == targets).float().mean().item()


def main():
    parser = argparse.ArgumentParser(description='Train gesture classifier from landmarks CSV')
    parser.add_argument('--csv', default='data/landmarks.csv', help='Path to CSV dataset')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--val-split', type=float, default=0.2, help='Validation split proportion')
    parser.add_argument('--onnx-out', default='model/model.onnx', help='ONNX model output path for frontend')
    parser.add_argument('--labels-out', default='model/labels.json', help='Labels JSON output path for frontend')
    parser.add_argument('--ckpt-out', default='model/best_model_state.pth', help='Path to save best PyTorch state_dict')
    args = parser.parse_args()

    X, y_text = load_dataset(args.csv)

    le = LabelEncoder()
    y = le.fit_transform(y_text)
    class_names = le.classes_.tolist()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.val_split, random_state=42, stratify=y
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MLP(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train.astype(np.int64))
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val.astype(np.int64))

    batch_size = 32
    def batches(Xt, yt, bs):
        for i in range(0, len(Xt), bs):
            yield Xt[i:i+bs], yt[i:i+bs]

    best_val_acc = 0.0
    best_state = None
    epochs = max(1, args.epochs)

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

        # Validation
        model.eval()
        with torch.no_grad():
            logits_val = model(X_val_t.to(device))
            val_loss = criterion(logits_val, y_val_t.to(device)).item()
            val_acc = accuracy(logits_val.cpu(), y_val_t)

        print(f"Epoch {epoch}/{epochs} - train_loss={np.mean(train_losses):.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            # Save checkpoint on improvement
            ckpt_dir = os.path.dirname(args.ckpt_out) or '.'
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(best_state, args.ckpt_out)

    if best_state is not None:
        model.load_state_dict(best_state)

    # Export ONNX
    onnx_dir = os.path.dirname(args.onnx_out) or '.'
    os.makedirs(onnx_dir, exist_ok=True)
    dummy = torch.zeros(1, 63, dtype=torch.float32).to(device)
    torch.onnx.export(
        model, dummy, args.onnx_out,
        input_names=['input'], output_names=['output'],
        opset_version=13, dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
    )

    # Save labels for frontend
    os.makedirs(os.path.dirname(args.labels_out), exist_ok=True)
    with open(args.labels_out, 'w', encoding='utf-8') as f:
        json.dump({"classes": class_names}, f, ensure_ascii=False, indent=2)

    print(f"Saved ONNX model to: {args.onnx_out}")
    print(f"Saved labels to: {args.labels_out}")


if __name__ == '__main__':
    main()
