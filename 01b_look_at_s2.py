# Piece 1b: open ONE Sentinel-2 chip (optical + infrared) and look at it.
# Run from the repo root:  python 01b_look_at_s2.py

import numpy as np
import rasterio
import matplotlib.pyplot as plt

# --- 1. Which chip? --------------------------------------------------
chip_name = "Ghana_103272"
# Check the exact file ending first:
#   ls data/sen1floods11_v1.1/data/S2L1CHand | head -3
s2_path = "data/sen1floods11_v1.1/data/S2L1CHand/" + chip_name + "_S2Hand.tif"
label_path = "data/sen1floods11_v1.1/data/LabelHand/" + chip_name + "_LabelHand.tif"

# --- 2. Read the files into numpy arrays ------------------------------
with rasterio.open(s2_path) as f:
    # float32 so that np.isnan() works (it crashes on whole numbers)
    s2 = f.read().astype(np.float32)        # shape: (bands, 512, 512)
    print("Band names:", f.descriptions)    # so we don't GUESS the indices

with rasterio.open(label_path) as f:
    label = f.read(1)                       # shape: (512, 512)

# --- 3. Print the facts we need --------------------------------------
# S2 values are reflectances, not decibels like the radar.
print("S2 shape:", s2.shape, s2.dtype)
print("NaN values in S2:", np.isnan(s2).sum())
for i in range(s2.shape[0]):
    print(f"  band index {i:2d}: min {np.nanmin(s2[i]):8.1f}  max {np.nanmax(s2[i]):8.1f}")

# Label values: -1 = no data, 0 = not water, 1 = water.
values, counts = np.unique(label, return_counts=True)
print("Label values:", values)
print("Pixel counts:", counts)

# --- 4. Pick the 3 bands we want ---------------------------------------
# Standard Sentinel-2 order: B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B10 B11 B12
#                     index:  0  1  2  3  4  5  6  7  8   9  10  11  12
# CONFIRM against the band names printed above.
green = s2[2]     # B3
nir = s2[7]       # B8
swir = s2[11]     # B11

# S2 is not in dB, so pick the display range from the image itself:
# ignore the darkest 2% and the brightest 2% of pixels.
def display_range(band):
    return np.nanpercentile(band, 2), np.nanpercentile(band, 98)

# --- 5. Show 3 bands + the label side by side --------------------------
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, band, title in [(axes[0], green, "Green (B3)"),
                        (axes[1], nir, "Near-infrared (B8)"),
                        (axes[2], swir, "Short-wave infrared (B11)")]:
    low, high = display_range(band)
    ax.imshow(band, cmap="gray", vmin=low, vmax=high)
    ax.set_title(title)

axes[3].imshow(label, cmap="viridis", vmin=-1, vmax=1)
axes[3].set_title("Label: -1 no data, 0 dry, 1 water")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("s2_preview.png")     # its own name, so piece 1's preview survives
plt.show()
