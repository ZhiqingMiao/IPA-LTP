# TRACON Data Preparation

[English](README.md) | [中文](GUIDE_ZH.md)

## Download the source data

Use the NASA Northern California TRACON archive for January–March 2006:

- https://data.nasa.gov/dataset/flight-tracks-northern-california-tracon
- https://c3.ndc.nasa.gov/dashlink/resources/132/

Download the five ZIP files listed in [downloads.json](downloads.json) into one directory, retaining their filenames. The preprocessing script verifies their SHA-256 hashes. Obtain and use the raw data under the upstream terms.

## Prepare the test set

Run from the repository root:

```bash
python data/prepare_tracon.py --raw-dir /path/to/archives
```

This creates `data/TRACON.npz` containing all 600 test segments. The [selection manifest](selection.csv) identifies the original records, source hashes, window locations and fixed training/validation/test assignments (4200/1200/600).

The script reconstructs one 396 s window per record using the original quality rules. It applies PCHIP at 4 s intervals, translates XY by +80000 m into the experiment coordinates, and resamples linearly to 67 positions at 6 s intervals. Independent Gaussian noise with a standard deviation of 400 m per coordinate is added using a record-specific seed: the first eight SHA-256 bytes of `TRACON-U400-v1|record_id`, interpreted as a big-endian integer. Reference and noisy positions are separately cast to float32 after float64 construction.

To prepare the fixed training and validation splits:

```bash
python data/prepare_tracon.py --raw-dir /path/to/archives --split validation
python data/prepare_tracon.py --raw-dir /path/to/archives --split train
```

The commands create `data/TRACON_validation.npz` and `data/TRACON_train.npz`, respectively. Train the domain-specific model with `python scripts/train.py --config train_tracon`.

## Run IPA-LTP

```bash
python scripts/evaluate.py --config tracon --device cuda
python scripts/summarize.py outputs/tracon
```

The configuration loads `checkpoints/tracon.pth`, trained independently on the TRACON training split. Use `--device cpu` for CPU inference. Regional Poisson clutter is generated during evaluation. The experiment uses recorded reference trajectories with synthetic measurement noise and clutter.
