# RAPIDS, phase 1: mapping floods from satellite radar

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Data](https://img.shields.io/badge/data-Sen1Floods11-0b7285)
![Sensors](https://img.shields.io/badge/sensors-Sentinel--1%20%2B%20Sentinel--2-6a4ce2)
![Test IoU](https://img.shields.io/badge/test%20water%20IoU-0.852-f47230)
![Hardware](https://img.shields.io/badge/trained%20on-MacBook%20M4-555555?logo=apple&logoColor=white)

Unpredictable weather is biggest probelm during flood and disaster so we i tend to use multiple models as the  clouds blind optical satellites. Radar doesn't care about clouds. So the question I started with was simple: how well can a small U-Net find flood water using Sentinel-1 radar alone? And what changes when you also give it four Sentinel-2 optical bands?

This phase is the first piece of RAPIDS, a disaster-response project I'm building.This is the imporatant part of the whole projects pipeline and the first step in the RAPIDS pipeline. I trained every model here on a MacBook (M4, using Apple's MPS GPU), with 3 random seeds per setup.CLAUDE coding and AI is used to assist my coding and i personally created teh architecture analyzedd the seeds and chips and the output image and came to the conclusion of grouping different satellite imaging to better output. Also i used hugging face open model and thats why the model is tested on bolivia with the model set of 1.75M.

<p align="center">
  <img src="figures/fig5_example_chip.png" width="100%">
</p>
<p align="center"><sub>One validation chip, picked on purpose because it is the radar model's worst case (the most missed water). It is not a typical chip. More on that below.</sub></p>

## Results

| Model | Test IoU (90 chips) | Bolivia IoU (15 chips, never seen) |
|---|---|---|
| Otsu threshold (baseline) | 0.554 | 0.718 |
| U-Net, radar only | 0.658 ± 0.007 | 0.651 ± 0.046 |
| U-Net, radar + optical | **0.852 ± 0.002** | **0.795 ± 0.002** |

Water IoU, pooled over all pixels of a split. U-Net rows are the mean ± std over 3 seeds (42, 1, 2). Otsu has no seeds, so it's a single number. All three are scored on exactly the same pixels.

<p align="center">
  <img src="figures/fig1_iou.png" width="75%">
</p>

Three things stand out to me:

- Adding the optical bands raised test IoU by about 0.19. That's the biggest gain in the project by far.
- On Bolivia, the old-school Otsu threshold beat my radar-only U-Net (0.718 vs 0.651). I didn't expect that. My guess is domain shift: Otsu picks a fresh threshold for every chip, while the U-Net learned fixed patterns from other countries. The radar model also wobbles a lot there (seeds score 0.62, 0.63 and 0.70).
- The fusion model is ahead on both splits and barely moves between seeds.

### Precision and recall

<p align="center">
  <img src="figures/fig2_precision_recall.png" width="100%">
</p>

IoU alone hides what kind of mistake a model makes. On Bolivia, the radar model is careful but misses water: precision 0.85, recall 0.74. Otsu goes the other way. It finds more of the water (recall 0.87) and pays for it with more false alarms (precision 0.80). Fusion lifts precision to 0.91 while keeping recall at 0.86, which is still slightly below Otsu's.

### Training

<p align="center">
  <img src="figures/fig3_training_curves.png" width="100%">
</p>

Both models stop improving well before epoch 100, and validation loss keeps sliding down with training loss, so I don't see classic overfitting. I keep the checkpoint with the best validation IoU. Picking the best epoch flatters the number a bit, so I also report the average over epochs 71 to 100:

| | Best epoch (val) | Plateau, epochs 71-100 (val) |
|---|---|---|
| Radar only | 0.636 ± 0.002 | 0.622 ± 0.001 |
| Radar + optical | 0.834 ± 0.002 | 0.814 ± 0.005 |

The test and Bolivia numbers above come from the best-epoch checkpoints. I didn't tune anything on the test or Bolivia splits.

## What the errors look like

I scored every validation chip separately with the radar-only model and looked at the worst ones by hand. Four patterns came out of that.

**1. Missed water is concentrated in a few chips.** Four chips out of 85 hold 41% of all the water the radar model missed. In the worst of them, the water is clearly there in the label and in the optical image, but the radar barely registers it. The example at the top is the worst one: the radar model gets IoU 0.31 on it and the fusion model gets 0.95.

<p align="center">
  <img src="figures/fig4_missed_water.png" width="100%">
</p>

**2. Dark ground that isn't water.** Smooth dry surfaces and radar shadow behind hills look dark in radar, just like calm water. This was the main false-alarm pattern in the worst chips I looked at.

**3. Thin things get blurred.** Narrow rivers and the edges of fields come out smoothed over. The U-Net shrinks the image to 1/8 of its size in the bottleneck, so fine detail has to survive through the skip connections.

**4. Per-chip IoU misleads.** On a chip with almost no water, a small false alarm drives IoU to near 0, even if the model is nearly perfect everywhere else. That's why every headline number here pools pixels over the whole split instead of averaging chip scores.

## How it works

**Data.** [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) v1.1, the hand-labelled part: 252 train, 89 validation, 90 test and 15 Bolivia chips, each 512 × 512 pixels at 10 m. Labels are -1 (no data), 0 (dry) and 1 (water).

**Inputs.** Radar: the VV and VH bands of Sentinel-1. Optical (fusion only): Sentinel-2 bands B3 (green), B8 (near infrared), B11 and B12 (shortwave infrared). I picked those because water absorbs near and shortwave infrared strongly.

**Preprocessing.**
- Each band is normalised with a mean and std computed on the train split only, so nothing leaks from validation or test.
- Radar pixels with no data are filled with 0 and their label is set to -1, so the loss and the scores ignore them.
- Sentinel-2 stores missing data as 0. I fill those pixels with 0 too but keep their labels, so the radar and fusion models are scored on the same pixels.

**Model.** A plain U-Net: three down-sampling steps, two 3 × 3 conv + batch norm + ReLU blocks per level, bilinear up-sampling and skip connections. 32 channels in the first layer, 1.95 M parameters. 2 input channels for radar, 6 for fusion.

**Training.** Cross-entropy with class weights 1 (dry) and 3 (water), because water is about 1 pixel in 10. AdamW, learning rate 1e-3 with a cosine schedule, batch size 8, 100 epochs, random 256 × 256 crops. Evaluation always uses the full 512 × 512 chips.

## Run it yourself

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch rasterio numpy matplotlib
```

Put Sen1Floods11 v1.1 in `data/sen1floods11_v1.1/` (the folder should contain `data/` and `splits/`). Then, from the repo root:

```bash
python 02_compute_stats.py           # radar mean/std from the train split -> stats.json
python 02c_compute_s2_stats.py       # optical mean/std -> stats_s2.json
python train.py 42                   # one training run, seed 42
python evaluate.py                   # radar-only checkpoints
python evaluate_fusion.py            # fusion checkpoints
python otsu_baseline.py              # Otsu baseline on the same pixels
python error_analysis.py             # per-chip scores and error maps
python make_figures.py               # figures 1-4 (only needs the CSV files)
python make_example_figure.py        # figure 5 (needs data + checkpoints)
```

A few honest notes on running it:
- `train.py` is currently set up for the fusion runs (`USE_S2 = True`). For radar only, set `USE_S2 = False` and change `RUN_NAME`.
- The scripts write their logs and results to the repo root. I moved them into `logs/` and `results/` by hand afterwards.
- `data/` and `checkpoints/` are not in the repo. The data is public, and the checkpoints are about 8 MB each if anyone wants them.

## Which file is which

| File | What it is |
|---|---|
| `logs/run1_base32_log.csv` | Radar only, seed 42 |
| `logs/run2_base32_seed1_log.csv`, `..._seed2_log.csv` | Radar only, seeds 1 and 2. Same model as run 1. The "run2" in the name is historical. |
| `logs/run2_base64_log.csv` | A wider model (64 channels) I tried. I overwrote most of its log by accident, so only epoch 1 survives and I don't report it. |
| `logs/run3_fusion_seed*_log.csv` | Radar + optical, seeds 42, 1 and 2 |
| `logs/*.txt` | Console output of the same runs |
| `results/results.csv`, `results_fusion.csv`, `results_otsu.csv` | Scores per checkpoint and split (what the figures read) |
| `results/nan_check.txt`, `s2_stats.txt` | Data checks before training |
| `error_analysis/valid/per_chip.csv` | Per-chip scores for the radar model on validation |

## Limitations

I'd rather list these myself than have someone else find them.

- **The labels come partly from the optical image.** Sen1Floods11's hand labels were drawn with Sentinel-2 imagery in view. You can see it in the example at the top: the label's no-data area at the bottom matches the clouds in the optical image. So when the fusion model sees optical bands, it is partly looking at the same thing the labeller looked at. Some of the 0.19 gain may come from that rather than from better flood detection. I haven't measured how much.
- **No cloud handling.** In a real flood, the optical image is often clouded over. The fusion numbers assume a usable optical image exists. That's a big assumption.
- **Bolivia is small.** 15 chips from one event. Treat the Bolivia numbers as a hint, not a verdict.
- **3 seeds is few.** A std from three values is a rough estimate.
- **I didn't make the Otsu masks.** They ship with the dataset, and I don't know the exact settings used to make them.
- **No comparison with published models yet.** Papers on Sen1Floods11 use different metrics, bands and splits. I haven't checked them carefully enough to put my numbers next to theirs, so I don't.

## What's next

Phase 2 is uncertainty: making the model say how sure it is about each pixel, so a user knows which parts of the map to trust. I'd also like to test the label question above by scoring the models against labels that don't come from optical imagery.

## How I built this

I'm a master's student learning this field, and I built this with Claude (Anthropic's AI) as a tutor. Claude explained the concepts, helped plan the experiments, gave reference code for most scripts, and wrote the figure scripts and the first draft of this README. I made the decisions, typed and debugged the code, wrote the evaluation logic, the Otsu scoring and the Sentinel-2 part of the dataset myself, ran every experiment, and checked every number here against the result files. I can explain any line in this repo, and I'm happy to.

## Data credit

Bonafilia, D., Tellman, B., Anderson, T. and Issenberg, E. (2020). *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1.* CVPR Workshops.
