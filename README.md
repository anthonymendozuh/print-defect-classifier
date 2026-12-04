# 3d print defect classifier

resnet-18 (imagenet) fine-tuned to tell which printer subsystem caused a failed print: **nozzle**, **filament**, or **plate**.

## where the code is

| file | what it does |
|---|---|
| `prepare_data.py` | downloads the hu et al. (2024) fdm defect set (1,912 imgs) from hugging face, maps labels to subsystems, 80/20 split |
| `train.py` | **training** – fine-tunes resnet-18, saves `results/best.pt`, `history.csv`, `curves.png` |
| `evaluate.py` | tests on unseen images in `data/k2/` (own prints or web images with a known cause), saves confusion matrix + per-image csv |
| `predict.py` | **inference / demo** – prints confidence per subsystem for any image |
| `common.py` | shared model, transforms, device selection |

label mapping (in `prepare_data.py`):

| source label | subsystem |
|---|---|
| Stringing | filament |
| Cracking | nozzle |
| Warping, Off_platform | plate |
| Layer_shifting | dropped (mechanical) |

## requirements

python 3.9+ and the packages in `requirements.txt`:
torch, torchvision, datasets, pillow, scikit-learn, matplotlib

## how to run

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python prepare_data.py          # ~6 gb download, builds data/public/
python train.py --epochs 10     # ~8 min on apple silicon (mps)
```

test on unseen images: put jpg/png files in `data/k2/filament/`, `data/k2/nozzle/`, `data/k2/plate/` by known cause. these can be photos of your own failed prints or web images where the cause is known, as long as none of them are from the training dataset. then:

```bash
python evaluate.py
python predict.py some_failed_print.jpg
```

uses cuda or apple silicon (mps) automatically, falls back to cpu.

## data

hu, w. et al. (2024). real-time defect detection for fff 3d printing using lightweight model deployment. *int. j. adv. manuf. technol.* 134, 4871–4885. hosted at `ppak10/Additive-Manufacturing-Benchmark` (config `fdm_3d_printing_defect`).
