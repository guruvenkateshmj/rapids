# make_example_figure.py: one chip, radar-only model vs radar + optical model.
# Run from the repo root:  python make_example_figure.py
#
# Needs the data folder and two checkpoints. Runs on the CPU (2 predictions,
# a few seconds). Saves figures/fig5_example_chip.png.
#
# The chip is NOT a typical one. It is chosen on purpose: the validation chip
# where the radar-only model missed the most water (top of per_chip.csv when
# sorted by missed pixels). The README caption has to say so.

import os

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from matplotlib.patches import Patch

from dataset import Sen1Floods11Dataset, S2_DIR
from unet_model import UNet

CHIP = "Ghana_1033830"
SPLIT = "valid"
RADAR_CHECKPOINT = "checkpoints/run1_base32_best.pt"        # seed 42
FUSION_CHECKPOINT = "checkpoints/run3_fusion_seed42_best.pt"  # seed 42
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Same colours as error_analysis.py.
COLOURS = {
    "dry, correct": (0.85, 0.85, 0.85),
    "water, correct": (0.20, 0.45, 0.90),
    "false alarm": (0.90, 0.20, 0.20),
    "missed water": (1.00, 0.65, 0.00),
    "no data": (0.0, 0.0, 0.0),
}


def predict(checkpoint, in_channels, use_s2):
    # Load the chip exactly like evaluate.py does, then run the model on it.
    data = Sen1Floods11Dataset(SPLIT, crop_size=None, use_s2=use_s2)
    index = data.chip_names.index(CHIP)
    image, label = data[index]
    model = UNet(in_channels=in_channels, base=32)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        logits = model(image.unsqueeze(0))        # add a batch dim of 1
        pred = logits.argmax(dim=1)[0]            # back to (512, 512)
    return image.numpy(), label.numpy(), pred.numpy()


def chip_iou(pred, label):
    tp = ((pred == 1) & (label == 1)).sum()
    fp = ((pred == 1) & (label == 0)).sum()
    fn = ((pred == 0) & (label == 1)).sum()
    return tp / max(tp + fp + fn, 1)


def error_map(pred, label):
    # One colour per pixel: what kind of right or wrong it is.
    err = np.zeros(label.shape + (3,))
    err[(pred == 0) & (label == 0)] = COLOURS["dry, correct"]
    err[(pred == 1) & (label == 1)] = COLOURS["water, correct"]
    err[(pred == 1) & (label == 0)] = COLOURS["false alarm"]
    err[(pred == 0) & (label == 1)] = COLOURS["missed water"]
    err[label == -1] = COLOURS["no data"]
    return err


radar_image, label, radar_pred = predict(RADAR_CHECKPOINT, 2, False)
_, _, fusion_pred = predict(FUSION_CHECKPOINT, 6, True)

# Hand label as a picture: dry grey, water blue, no data black.
label_rgb = np.zeros(label.shape + (3,))
label_rgb[label == 0] = COLOURS["dry, correct"]
label_rgb[label == 1] = COLOURS["water, correct"]
label_rgb[label == -1] = COLOURS["no data"]

# Optical false colour: SWIR1, NIR, green as red, green, blue.
# Water absorbs SWIR and NIR but not green, so it shows up blue.
# Clouds show up pink/white. Each band is stretched
# between its 2nd and 98th percentile so the picture isn't washed out.
with rasterio.open(S2_DIR + CHIP + "_S2Hand.tif") as f:
    s2 = f.read()[[11, 7, 2]].astype(np.float32)     # B11, B8, B3
optical = np.zeros((s2.shape[1], s2.shape[2], 3))
for b in range(3):
    low, high = np.percentile(s2[b], [2, 98])
    optical[:, :, b] = np.clip((s2[b] - low) / (high - low), 0, 1)

panels = [
    (radar_image[0], "Radar input (VV band)"),
    (optical, "Optical input (false colour)"),
    (label_rgb, "Hand label"),
    (error_map(radar_pred, label),
     f"Radar-only U-Net\nIoU {chip_iou(radar_pred, label):.2f}"),
    (error_map(fusion_pred, label),
     f"Radar + optical U-Net\nIoU {chip_iou(fusion_pred, label):.2f}"),
]

fig, axes = plt.subplots(1, 5, figsize=(20, 4.9))
for ax, (picture, title) in zip(axes, panels):
    if picture.ndim == 2:
        ax.imshow(picture, cmap="gray", vmin=-3, vmax=3)
    else:
        ax.imshow(picture)
    ax.set_title(title, fontsize=12)
    ax.axis("off")

fig.legend(handles=[Patch(color=c, label=k) for k, c in COLOURS.items()],
           loc="lower center", ncol=5, frameon=False, fontsize=11)
fig.suptitle(f"{CHIP} (validation). Chosen on purpose: the radar model's "
             f"worst chip for missed water", fontsize=13)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(f"{OUT_DIR}/fig5_example_chip.png", dpi=120)
plt.close(fig)
print("Saved fig5_example_chip.png")
print(f"Radar-only IoU {chip_iou(radar_pred, label):.3f}, "
      f"radar + optical IoU {chip_iou(fusion_pred, label):.3f}")
