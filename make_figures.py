# make_figures.py: draws figures 1 to 4 for the README from the CSV files.
# Run from the repo root:  python make_figures.py
#
# Needs only matplotlib. No model, no GPU, no data folder.
# Saves 4 PNG files into figures/.
#
# Figure 5 (one example chip) needs the models, so it has its own script:
# make_example_figure.py

import csv
import os
import statistics

import matplotlib.pyplot as plt

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# One colour per method, the same in every figure.
GREY = "#8c8c8c"      # Otsu threshold (the baseline, kept plain on purpose)
BLUE = "#257de0"      # U-Net, radar only
ORANGE = "#f47230"    # U-Net, radar + optical
MISSED = "#ffa600"    # missed water (same orange as error_analysis.py)

RADAR_LOGS = [
    "logs/run1_base32_log.csv",          # seed 42
    "logs/run2_base32_seed1_log.csv",    # seed 1 (old name, same model)
    "logs/run2_base32_seed2_log.csv",    # seed 2 (old name, same model)
]
FUSION_LOGS = [
    "logs/run3_fusion_seed42_log.csv",
    "logs/run3_fusion_seed1_log.csv",
    "logs/run3_fusion_seed2_log.csv",
]

# Same look for every figure: no top/right box lines, light grid.
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})


def read_csv(path):
    # Returns a list of rows. Each row is a dict: column name -> text.
    with open(path) as f:
        return list(csv.DictReader(f))


def mean_std(rows, split, column):
    # Mean and std of one column over the seeds, for one split.
    values = [float(r[column]) for r in rows if r["split"] == split]
    if len(values) > 1:
        std = statistics.stdev(values)
    else:
        std = 0.0          # Otsu has no seeds: one number, no spread
    return statistics.mean(values), std


# --- Results files -----------------------------------------------------
otsu = read_csv("results/results_otsu.csv")
radar = read_csv("results/results_radar.csv")
fusion = read_csv("results/results_fusion.csv")

METHODS = [
    ("Otsu threshold", otsu, GREY),
    ("U-Net, radar only", radar, BLUE),
    ("U-Net, radar + optical", fusion, ORANGE),
]
SPLITS = [
    ("test", "Test\n(90 chips)"),
    ("bolivia", "Bolivia, never seen\n(15 chips)"),
]


def grouped_bars(ax, column, title):
    # One group of 3 bars per split. Error bars = std over 3 seeds.
    width = 0.26
    for i, (name, rows, colour) in enumerate(METHODS):
        for j, (split, _) in enumerate(SPLITS):
            mean, std = mean_std(rows, split, column)
            x = j + (i - 1) * width
            if j == 0:
                label = name       # only label once, for the legend
            else:
                label = None
            ax.bar(x, mean, width * 0.92, yerr=std, capsize=4,
                   color=colour, label=label)
            ax.text(x, mean + std + 0.02, f"{mean:.2f}",
                    ha="center", fontsize=9)
    ax.set_xticks(range(len(SPLITS)))
    ax.set_xticklabels([text for _, text in SPLITS])
    ax.set_ylim(0, 1.08)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


# --- Figure 1: water IoU -----------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.8))
grouped_bars(ax, "iou", "Water IoU (higher is better)")
ax.set_ylabel("Water IoU")
ax.legend(loc="upper left", frameon=False, fontsize=9)
fig.text(0.01, 0.01, "U-Net bars: mean of 3 seeds, error bar = std. "
         "Otsu: one fixed method, no seeds.", fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT_DIR}/fig1_iou.png", dpi=150)
plt.close(fig)
print("Saved fig1_iou.png")


# --- Figure 2: precision and recall ------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
grouped_bars(axes[0], "precision",
             "Precision: of what it called water, how much was water?")
grouped_bars(axes[1], "recall",
             "Recall: of the real water, how much did it find?")
axes[0].set_ylabel("Score")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
           fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{OUT_DIR}/fig2_precision_recall.png", dpi=150)
plt.close(fig)
print("Saved fig2_precision_recall.png")


# --- Figure 3: training curves -----------------------------------------
def draw_curves(ax, paths, column, colour, name):
    # Solid line = mean of the 3 seeds. Shaded band = lowest to highest seed.
    runs = []
    for path in paths:
        runs.append([float(r[column]) for r in read_csv(path)])
    epochs = list(range(1, len(runs[0]) + 1))
    mean, low, high = [], [], []
    for values in zip(*runs):          # values = the 3 seeds at one epoch
        mean.append(statistics.mean(values))
        low.append(min(values))
        high.append(max(values))
    ax.fill_between(epochs, low, high, color=colour, alpha=0.2, linewidth=0)
    ax.plot(epochs, mean, color=colour, linewidth=2, label=name)


fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
panels = [
    ("train_loss", "Training loss"),
    ("val_loss", "Validation loss"),
    ("val_iou", "Validation water IoU"),
]
for ax, (column, title) in zip(axes, panels):
    draw_curves(ax, RADAR_LOGS, column, BLUE, "U-Net, radar only")
    draw_curves(ax, FUSION_LOGS, column, ORANGE, "U-Net, radar + optical")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
axes[2].axvspan(71, 100, color="#cccccc", alpha=0.35, linewidth=0)
axes[2].text(85.5, 0.42, "plateau\n(epochs 71-100)", ha="center",
             fontsize=8, color="#555555")
axes[2].legend(loc="lower right", frameon=False, fontsize=9)
fig.text(0.01, 0.01, "Line = mean of 3 seeds. Band = lowest to highest seed.",
         fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT_DIR}/fig3_training_curves.png", dpi=150)
plt.close(fig)
print("Saved fig3_training_curves.png")


# --- Figure 4: where the radar model misses water -----------------------
# From error_analysis.py: radar-only model (seed 42), validation chips.
chips = read_csv("error_analysis/valid/per_chip.csv")
chips.sort(key=lambda r: int(r["fn"]), reverse=True)     # most missed first
missed = [int(r["fn"]) for r in chips]
total = sum(missed)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Left: the 12 chips with the most missed water pixels.
top = chips[:12]
names = [r["chip"] for r in top][::-1]             # reversed: worst on top
values = [int(r["fn"]) / 1000 for r in top][::-1]
colours = [MISSED if i >= 8 else GREY for i in range(12)]   # top 4 coloured
axes[0].barh(names, values, color=colours)
axes[0].set_xlabel("Missed water pixels (thousands)")
axes[0].set_title("The 12 chips with the most missed water")
axes[0].grid(axis="y", visible=False)

# Right: running share of all missed water, worst chip first.
running = 0
shares = []
for m in missed:
    running += m
    shares.append(100 * running / total)
x = list(range(1, len(shares) + 1))
axes[1].plot(x, shares, color=BLUE, linewidth=2)
axes[1].plot(4, shares[3], "o", color=MISSED, markersize=9)
axes[1].annotate(f"4 of {len(chips)} chips = {shares[3]:.0f}%\nof all missed water",
                 xy=(4, shares[3]), xytext=(18, shares[3] - 22),
                 arrowprops={"arrowstyle": "->", "color": "#555555"},
                 fontsize=10)
axes[1].set_xlabel("Number of chips (worst first)")
axes[1].set_ylabel("Share of all missed water (%)")
axes[1].set_ylim(0, 102)
axes[1].set_title("Missed water is concentrated in a few chips")

fig.text(0.01, 0.01, f"Radar-only U-Net (seed 42), validation split. "
         f"{len(chips)} of 89 chips scored; 4 had no water and none predicted.",
         fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT_DIR}/fig4_missed_water.png", dpi=150)
plt.close(fig)
print("Saved fig4_missed_water.png")
print(f"Top 4 chips hold {shares[3]:.1f}% of missed water")
