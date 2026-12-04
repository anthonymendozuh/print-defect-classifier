# tests the trained model on your own k2 photos: data/k2/{filament,nozzle,plate}/*.jpg
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from common import eval_tf, get_device, load_checkpoint

EXTS = {".jpg", ".jpeg", ".png"}  # export iphone heic photos as jpg first


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/k2")
    p.add_argument("--ckpt", default="results/best.pt")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    device = get_device()
    model, classes = load_checkpoint(args.ckpt, device)

    y_true, y_pred, rows = [], [], []
    for ci, cls in enumerate(classes):
        folder = Path(args.data) / cls
        if not folder.exists():
            continue  # fine if you don't have photos for a class yet
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            x = eval_tf(Image.open(f).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), 1)[0].cpu()
            pred = int(probs.argmax())
            y_true.append(ci)
            y_pred.append(pred)
            rows.append([f.name, cls, classes[pred], *[f"{v:.3f}" for v in probs.tolist()]])

    if not y_true:
        print("no images found in", args.data)
        return

    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    print(f"k2 test accuracy: {acc:.3f} ({len(y_true)} images)\n")
    labels = list(range(len(classes)))
    print(classification_report(y_true, y_pred, labels=labels, target_names=classes, zero_division=0))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    with open(out / "k2_predictions.csv", "w", newline="") as f:
        csv.writer(f).writerows([["file", "true", "pred", *classes], *rows])

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Greens")
    plt.title(f"k2 test set (acc {acc:.2f})")
    plt.savefig(out / "k2_confusion.png", dpi=150, bbox_inches="tight")
    print("saved", out / "k2_predictions.csv", "and", out / "k2_confusion.png")


if __name__ == "__main__":
    main()
