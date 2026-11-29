# Piece 2d: compute Sentinel-2 statistics from the TRAIN split only.
# Run from the repo root:  python 02c_compute_s2_stats.py | tee s2_stats.txt
#
# Output: stats_s2.json (the radar stats in stats.json stay untouched).
# Bands kept: B3 green, B8 near-infrared, B11 + B12 short-wave infrared.

import json
import time
import numpy as np
import rasterio
ROOT = "data/sen1floods11_v1.1"
SPLIT_FILE = ROOT + "/splits/flood_train_data.txt"
S2_DIR = ROOT + "/data/S2L1CHand/"
BANDS = [2, 7, 11, 12]
NAMES = ["B3 green", "B8 NIR", "B11 SWIR1", "B12 SWIR2"]

# --- 1. Read the list of training chips -------------------------------
with open(SPLIT_FILE) as f:
    chip_names = [line.strip() for line in f if line.strip()]
print("Training chips:", len(chip_names))

# --- 2. Running totals, one value per band (4 bands) -----------------
band_sum = np.zeros(4, dtype=np.float64)      # sum of x
band_sum_sq = np.zeros(4, dtype=np.float64)   # sum of x squared
band_count = np.zeros(4, dtype=np.int64)      # valid pixels
nan_count = 0                                 # missing values stored as NaN
zero_count = np.zeros(4, dtype=np.int64)      # missing values stored as 0

start = time.time()
for i, name in enumerate(chip_names):
    with rasterio.open(S2_DIR + name + "_S2Hand.tif") as f:
        s2 = f.read()[BANDS].astype(np.float64)      # (4, 512, 512)

    # Count both kinds of "missing", then treat zeros like NaN,
    # so nansum skips them and they don't drag the mean down.
    nan_count += int(np.isnan(s2).sum())
    zero_count += (s2 == 0).sum(axis=(1, 2))
    s2[s2 == 0] = np.nan

    valid = ~np.isnan(s2)
    band_count += valid.sum(axis=(1, 2))
    band_sum += np.nansum(s2, axis=(1, 2))
    band_sum_sq += np.nansum(s2 * s2, axis=(1, 2))

    if (i + 1) % 50 == 0:
        print(f"  {i + 1}/{len(chip_names)} chips done")

# --- 3. Turn totals into statistics -----------------------------------
mean = band_sum / band_count
std = np.sqrt(band_sum_sq / band_count - mean ** 2)
total_values = 4 * 512 * 512 * len(chip_names)

print(f"\nDone in {time.time() - start:.1f} s")
for k in range(4):
    print(f"{NAMES[k]:10s} mean {mean[k]:8.1f}  std {std[k]:7.1f}  "
          f"zeros {zero_count[k]:,}")
print(f"NaN values: {nan_count:,}  ({100.0 * nan_count / total_values:.4f} %)")


# --- 4. Save for dataset.py ------------------------------------------
stats = {
    "bands": BANDS,
    "band_names": NAMES,
    "mean": mean.tolist(),
    "std": std.tolist(),
    "nan_values": nan_count,
    "zero_values": zero_count.tolist(),
    "n_train_chips": len(chip_names),
}
with open("stats_s2.json", "w") as f:
    json.dump(stats, f, indent=2)
print("\nSaved stats_s2.json")


