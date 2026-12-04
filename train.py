# fine-tunes imagenet resnet-18 on data/public, saves best checkpoint + training curves
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from common import build_model, eval_tf, get_device, train_tf


def run_epoch(model, loader, loss_fn, device, opt=None):
    train = opt is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/public")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    device = get_device()
    print("device:", device)

    train_ds = datasets.ImageFolder(Path(args.data) / "train", train_tf)
    val_ds = datasets.ImageFolder(Path(args.data) / "val", eval_tf)
    classes = train_ds.classes  # alphabetical: filament, nozzle, plate
    print("classes:", classes, "| train", len(train_ds), "| val", len(val_ds))

    train_dl = DataLoader(train_ds, args.bs, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, args.bs, num_workers=2)

    # class weights so the bigger "plate" class doesn't dominate
    counts = Counter(train_ds.targets)
    w = torch.tensor([len(train_ds) / (len(classes) * counts[i]) for i in range(len(classes))])
    loss_fn = nn.CrossEntropyLoss(weight=w.to(device))

    model = build_model(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    history, best = [], 0.0
    for ep in range(1, args.epochs + 1):
        t = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, opt)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)
        sched.step()
        history.append([ep, tr_loss, tr_acc, va_loss, va_acc])
        print(f"ep {ep:2d} | train {tr_loss:.3f} / {tr_acc:.3f} | val {va_loss:.3f} / {va_acc:.3f} | {time.time()-t:.0f}s")
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, out / "best.pt")

    with open(out / "history.csv", "w", newline="") as f:
        csv.writer(f).writerows([["epoch", "train_loss", "train_acc", "val_loss", "val_acc"], *history])

    ep = [h[0] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(ep, [h[1] for h in history], label="train")
    a1.plot(ep, [h[3] for h in history], label="val")
    a1.set_title("loss"); a1.set_xlabel("epoch"); a1.legend()
    a2.plot(ep, [h[2] for h in history], label="train")
    a2.plot(ep, [h[4] for h in history], label="val")
    a2.set_title("accuracy"); a2.set_xlabel("epoch"); a2.legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    print(f"best val acc: {best:.3f} -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
