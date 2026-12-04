# demo: python predict.py photo1.jpg photo2.jpg ...  -> confidence per subsystem
import argparse

import torch
from PIL import Image

from common import eval_tf, get_device, load_checkpoint

FIX = {
    "nozzle": "check for a partial clog / raise hotend temp",
    "filament": "dry the filament",
    "plate": "clean the bed, check leveling / z-offset",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--ckpt", default="results/best.pt")
    args = p.parse_args()

    device = get_device()
    model, classes = load_checkpoint(args.ckpt, device)

    for path in args.images:
        x = eval_tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), 1)[0].cpu().tolist()
        ranked = sorted(zip(classes, probs), key=lambda t: -t[1])
        print(f"\n{path}")
        for cls, pr in ranked:
            print(f"  {cls:9s} {pr*100:5.1f}%  {'#' * int(pr * 30)}")
        top = ranked[0][0]
        print(f"  -> likely {top} issue: {FIX.get(top, '')}")


if __name__ == "__main__":
    main()
