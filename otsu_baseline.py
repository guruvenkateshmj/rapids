# Baseline: Otsu thresholding (classic, no deep learning, no training).
# Run from the repo root:  python -u otsu_baseline.py | tee results/results_otsu.txt
#
# Sen1Floods11 ships ready-made Otsu water masks computed from the radar
# (folder S1OtsuLabelHand). We score them against the hand labels, using
# EXACTLY the same pixels and the same IoU code as evaluate.py, so the
# comparison with the U-Net is fair.
# No randomness here, so no seeds: one number per split.

import numpy as np
import rasterio
import torch

from dataset import Sen1Floods11Dataset

OTSU_DIR = "data/sen1floods11_v1.1/data/S1OtsuLabelHand/"
OTSU_ENDING = "_S1OtsuLabelHand.tif"     # check with: ls <OTSU_DIR> | head -3
SPLITS = ["valid", "test", "bolivia"]


def evaluate_otsu(split):
    # The dataset gives us the hand labels with the SAME masking as the
    # U-Net evaluation (no-data and missing-radar pixels are -1).
    data = Sen1Floods11Dataset(split, crop_size=None)
    tp = fp = fn = 0
    for i in range(len(data)):
        _, labels = data[i]                         # (512, 512) tensor
        name = data.chip_names[i]

        # TODO 1 (2 lines): open this chip's Otsu file and read band 1
        #   into a variable called otsu.  (Same pattern as piece 1.)
        with rasterio.open(OTSU_DIR + name + OTSU_ENDING) as f:
                otsu = f.read(1)

        # TODO 2 (1 line): turn otsu into preds: 1 where Otsu says water,
        #   0 everywhere else. Then make it a torch tensor.
        preds = torch.from_numpy( (otsu == 1).astype(np.int64))
        tp += ((preds == 1) & (labels == 1)).sum().item()
        fp += ((preds == 1) & (labels == 0)).sum().item()
        fn += ((preds == 0) & (labels == 1)).sum().item()

    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return iou, precision, recall, len(data)


with open("results/results_otsu.csv", "w") as f:
    f.write("method,split,chips,iou,precision,recall\n")
    for split in SPLITS:
        iou, precision, recall, n = evaluate_otsu(split)
        print(f"  {split:8s} ({n:3d} chips)  IoU {iou:.4f}  "
              f"precision {precision:.4f}  recall {recall:.4f}")
        f.write(f"otsu,{split},{n},{iou:.6f},{precision:.6f},{recall:.6f}\n")
print("\nSaved results/results_otsu.csv")
