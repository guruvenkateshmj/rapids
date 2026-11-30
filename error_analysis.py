# Error analysis: WHERE and WHY does the model fail?
# Run from the repo root:  python -u error_analysis.py | tee error_analysis_valid.txt
#
# For one checkpoint and one split, it:
#   1. scores every chip on its own (per-chip IoU, false alarms, misses)
#   2. groups the scores by country and by how much water a chip has
#   3. saves pictures of the worst chips: radar, truth, prediction, errors
#
# Rule: use "valid" to DECIDE what to fix next. "bolivia" / "test" are
# spent: look at them only to DESCRIBE the model, never to change it.

import os
import csv
import matplotlib
matplotlib.use("Agg")                  # save pictures to files, no pop-up windows
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from dataset import Sen1Floods11Dataset
from unet_model import UNet

# --- Settings -----------------------------------------------------------
CHECKPOINT = "checkpoints/radar_seed42_best.pt"     # seed 42
BASE = 32
SPLIT = "valid"                  # change to "bolivia" only for describing
N_WORST = 8                      # how many worst chips to draw
OUT_DIR = f"error_analysis/{SPLIT}"

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("Device:", device)

model = UNet(base=BASE).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

data = Sen1Floods11Dataset(SPLIT, crop_size=None)
os.makedirs(OUT_DIR, exist_ok=True)

# --- 1. Score every chip on its own ------------------------------------
rows = []         # one dict per chip
keep = {}         # pictures we may draw later: name -> (vv, label, pred)
with torch.no_grad():
    for i in range(len(data)):
        name = data.chip_names[i]
        image, label = data[i]                      # one full 512 x 512 chip
        logits = model(image.unsqueeze(0).to(device))   # add a batch dim of 1
        pred = logits.argmax(dim=1)[0].cpu()            # back to (512, 512)

        tp = int(((pred == 1) & (label == 1)).sum())
        fp = int(((pred == 1) & (label == 0)).sum())
        fn = int(((pred == 0) & (label == 1)).sum())
        valid_px = int((label != -1).sum())
        water_px = int((label == 1).sum())

        # A chip with no water and no water predicted has nothing to score:
        # IoU would be 0 / 0. We mark it as None and count it separately.
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None

        rows.append({
            "chip": name,
            "country": name.split("_")[0],
            "iou": iou,
            "tp": tp, "fp": fp, "fn": fn,
            "water_pct": 100.0 * water_px / max(valid_px, 1),
            "nodata_pct": 100.0 * (label == -1).sum().item() / label.numel(),
        })
        keep[name] = (image[0].numpy(), label.numpy(), pred.numpy())

scored = [r for r in rows if r["iou"] is not None]
empty = len(rows) - len(scored)
scored.sort(key=lambda r:r["fp"]+r["fn"], reverse=True)               # worst first

with open(f"{OUT_DIR}/per_chip.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(scored)

# --- 2. Summaries -------------------------------------------------------
print(f"\n{SPLIT}: {len(rows)} chips, {len(scored)} scored, "
      f"{empty} with no water at all (nothing to find, nothing predicted)")
total_fp = sum(r["fp"] for r in scored)
total_fn = sum(r["fn"] for r in scored)
print(f"Wrong pixels: {total_fp:,} false alarms vs {total_fn:,} missed water "
      f"({100 * total_fp / max(total_fp + total_fn, 1):.0f}% / "
      f"{100 * total_fn / max(total_fp + total_fn, 1):.0f}%)")

print("\nWorst chips:")
for r in scored[:N_WORST]:
    print(f"  {r['chip']:<18} IoU {r['iou']:.3f}  water {r['water_pct']:5.1f}%  "
          f"FP {r['fp']:>7,}  FN {r['fn']:>7,}")
print("\nBest chips (highest IoU):")
by_iou = sorted(scored, key=lambda r: r["iou"])
for r in by_iou[-3:]:
    print(f"  {r['chip']:<18} IoU {r['iou']:.3f}  water {r['water_pct']:5.1f}%")

print("\nMean per-chip IoU by country:")
for country in sorted(set(r["country"] for r in scored)):
    ious = [r["iou"] for r in scored if r["country"] == country]
    print(f"  {country:<12} {np.mean(ious):.3f}   ({len(ious)} chips)")

print("\nMean per-chip IoU by how much water the chip has:")
groups = [("under 1% water", 0, 1), ("1-10% water", 1, 10), ("over 10% water", 10, 101)]
for label_text, low, high in groups:
    ious = [r["iou"] for r in scored if low <= r["water_pct"] < high]
    if ious:
        print(f"  {label_text:<16} {np.mean(ious):.3f}   ({len(ious)} chips)")

# --- 3. Pictures of the worst chips ------------------------------------
# Error map colours: grey = correct dry, blue = correct water,
# red = false alarm, orange = missed water, black = no data.
colours = {
    "dry ok": (0.85, 0.85, 0.85),
    "water ok": (0.20, 0.45, 0.90),
    "false alarm": (0.90, 0.20, 0.20),
    "missed water": (1.00, 0.65, 0.00),
    "no data": (0.0, 0.0, 0.0),
}
for rank, r in enumerate(scored[:N_WORST], start=1):
    vv, label, pred = keep[r["chip"]]
    err = np.zeros(label.shape + (3,))
    err[(pred == 0) & (label == 0)] = colours["dry ok"]
    err[(pred == 1) & (label == 1)] = colours["water ok"]
    err[(pred == 1) & (label == 0)] = colours["false alarm"]
    err[(pred == 0) & (label == 1)] = colours["missed water"]
    err[label == -1] = colours["no data"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    axes[0].imshow(vv, cmap="gray", vmin=-3, vmax=3)
    axes[0].set_title("VV radar (normalised)")
    axes[1].imshow(label, cmap="viridis", vmin=-1, vmax=1)
    axes[1].set_title("Truth: -1 / 0 / 1")
    axes[2].imshow(pred, cmap="viridis", vmin=-1, vmax=1)
    axes[2].set_title("Prediction")
    axes[3].imshow(err)
    axes[3].set_title("Errors")
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=k) for k, c in colours.items()],
               loc="lower center", ncol=5, frameon=False)
    fig.suptitle(f"#{rank} worst: {r['chip']}   IoU {r['iou']:.3f}   "
                 f"water {r['water_pct']:.1f}%")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(f"{OUT_DIR}/{rank:02d}_{r['chip']}.png", dpi=110)
    plt.close(fig)

print(f"\nSaved {OUT_DIR}/per_chip.csv and {min(N_WORST, len(scored))} pictures in {OUT_DIR}/")
