# builds data/public/{train,val}/{filament,nozzle,plate} from the hu et al. (2024) fdm defect set
import argparse
import io
import random
import shutil
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from PIL import Image

# source label -> printer subsystem. None = dropped
LABEL_MAP = {
    "Cracking": "nozzle",      # layer separation, low hotend temp / under-extrusion
    "Stringing": "filament",   # wet filament
    "Warping": "plate",
    "Off_platform": "plate",
    "Layer_shifting": None,    # mechanical (belts/motors), not one of our 3 classes
}


def to_pil(img):
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, dict):
        img = img["bytes"]
    return Image.open(io.BytesIO(img))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/public")
    p.add_argument("--val", type=float, default=0.2)
    p.add_argument("--extra", help="optional folder already split into filament/ nozzle/ plate/")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    random.seed(args.seed)

    ds = load_dataset("ppak10/Additive-Manufacturing-Benchmark", "fdm_3d_printing_defect", split="train")

    # group images by subsystem
    groups = {}
    for i, row in enumerate(ds):
        cls = LABEL_MAP.get(row["label"])
        if cls:
            groups.setdefault(cls, []).append(("hf", i, row))

    if args.extra:
        for cls_dir in Path(args.extra).iterdir():
            if cls_dir.is_dir():
                for f in cls_dir.glob("*"):
                    if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        groups.setdefault(cls_dir.name, []).append(("file", f, None))

    counts = Counter()
    for cls, items in groups.items():
        random.shuffle(items)  # stratified split per class
        n_val = int(len(items) * args.val)
        for j, (src, key, row) in enumerate(items):
            split = "val" if j < n_val else "train"
            d = out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            img = to_pil(row["image"]) if src == "hf" else Image.open(key)
            img.convert("RGB").save(d / f"{src}_{j:05d}.jpg", quality=95)
            counts[(split, cls)] += 1

    for (split, cls), n in sorted(counts.items()):
        print(f"{split:5s} {cls:9s} {n}")


if __name__ == "__main__":
    main()
