# IPA-LTP: Radar Target Tracking and Multi-Step Prediction From Measurements in Clutter

[English](README.md) | [中文](GUIDE_ZH.md)

This repository provides the implementation of IPA-LTP for current-position estimation and multi-step prediction of confirmed radar tracks. IPA-LTP combines an IMM-PDA front end with a frozen InforMTP predictor. Conditional soft input converts candidate measurements into a position history, and the one-step prediction feeds back into the next scan's association process.

## Repository Structure

```text
ipa_ltp/             Tracking, prediction and network implementation
checkpoints/         Frozen synthetic and TRACON models
configs/             Experiment and model configurations
scripts/             Training, evaluation and metric aggregation
data/                Synthetic inputs and TRACON preprocessing
results/reference/   IPA-LTP reference values from the paper
```

## Requirements

- Python 3.10
- NumPy 2.0.1
- SciPy 1.15.3
- PyTorch 2.5.1

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

For GPU inference, install a PyTorch build compatible with your CUDA environment. Use `--device cpu` to run without a GPU.

## Data and Pretrained Models

Synthetic evaluation data are provided in `data/`: `ID.npz` for the main and observation-stress experiments, `OOD.npz` for the response-shift experiment, and `duration_ood.npz` / `control.npz` for the duration-shift experiment and its paired control. Each file contains reference trajectories and target-originated noisy measurements. Clutter and missed detections are generated during evaluation.

Two pretrained models are included:

| Checkpoint | Use |
|---|---|
| `checkpoints/synthetic.pth` | Synthetic-data experiments, including motion-distribution shifts |
| `checkpoints/tracon.pth` | TRACON experiments with a model trained in that data domain |

The experiment configuration selects the checkpoint automatically. Model settings and normalization are stored in `configs/model.json`, `configs/tracker.json` and `checkpoints/manifest.json`. Evaluation loads the frozen weights directly.

For TRACON, download the five NASA archives listed in [data/tracon/downloads.json](data/tracon/downloads.json), place them in one directory, and run:

```bash
python data/prepare_tracon.py --raw-dir /path/to/nasa_zip_files
```

This creates `data/TRACON.npz` with the 600 test segments and synthetic position noise. See [TRACON preprocessing](data/tracon/README.md) for the data source, fixed splits and preprocessing procedure.

## Usage Workflow

Run the commands below from the repository root.

### 1. Run a small example

```bash
python scripts/evaluate.py --config main --ids 0,2 --realizations 1 --device cpu --output outputs_demo
python scripts/summarize.py outputs_demo/main
```

This evaluates trajectories 0 and 2 with one realization. Predictions are saved in `outputs_demo/main/`; the second command computes their metrics and writes `summary.json`.

### 2. Reproduce an experiment

```bash
python scripts/evaluate.py --config main --device cuda
python scripts/summarize.py outputs/main
```

Omitting `--ids` evaluates all trajectories selected by the configuration. The default is five realizations. Replace `main` in both commands with the desired configuration:

| Configuration | Experiment |
|---|---|
| `main` | Clutter intensity 2, detection probability 1 |
| `clutter5` / `clutter10` | Clutter intensity 5 / 10, detection probability 1 |
| `pd09` / `pd08` | Clutter intensity 2, detection probability 0.9 / 0.8 |
| `ood_response` | Low-maneuverability response shift |
| `ood_duration` / `ood_control` | High-maneuverability duration shift / paired control |
| `tracon` | Recorded TRACON reference trajectories with synthetic noise and clutter |

Clutter intensity is in units of 10⁻⁹ m⁻²/scan, over a fixed 400 km × 400 km region. The response-shift and duration-shift configurations each use 300 trajectories; the main, observation-stress and TRACON configurations use 600.

For example, after preparing TRACON data:

```bash
python scripts/evaluate.py --config tracon --device cuda
python scripts/summarize.py outputs/tracon
```

Use a new output directory for repeated runs, e.g. `--output outputs_repeat`, and pass `outputs_repeat/<configuration>` to the summary script.

### 3. Read the outputs

Each experiment directory contains:

- `run.json`: experiment settings, selected trajectories, model/data hashes and software versions.
- `<trajectory>_<realization>.npz`: current-position estimates, five-step predictions, input history, reference positions and observation hash.
- `summary.json`: per-horizon raw and bounded RMSE, mean prediction RMSE, trajectory-level sample SD, P99 and persistent-exceedance metrics.

The mean prediction RMSE is the arithmetic mean of the RMSE values for horizons 1–5. Summaries first average realizations within each trajectory, then compute statistics across trajectories. Use `results/reference/` to compare the IPA-LTP entries in the paper's tables:

| Reference file | Paper tables |
|---|---|
| `main_horizons.json` | Table III: per-horizon errors at clutter intensities 2, 5 and 10 |
| `stress_and_tracon.json` | Table VII: missed detections; Table VIII: motion-distribution shifts; Table IX: TRACON |

The JSON files retain unrounded values; the paper displays rounded values.

## Training

Prepare the synthetic training and validation data:

```bash
python data/prepare_synthetic.py
python scripts/train.py --config train_synthetic
```

The preparation script generates 4800 training and 600 validation trajectories, applies the original noise construction, and checks the arrays against the paper's data hashes. The trainer uses 30 input increments and a 35-step decoder sequence. Its loss is MSE over all 35 × 2 outputs: 30 current-position correction increments and five future motion increments.

For TRACON, use the same NASA archives as for evaluation:

```bash
python data/prepare_tracon.py --raw-dir /path/to/archives --split train
python data/prepare_tracon.py --raw-dir /path/to/archives --split validation
python scripts/train.py --config train_tracon
```

| Configuration | Epoch limit / early-stopping patience | Learning rate | Gradient clipping |
|---|---|---|---|
| `train_synthetic` | 10 / 3 | Adam, 1e-4 for epochs 1–2, then halved each epoch | None |
| `train_tracon` | 40 / 8 | Adam, 1e-4; validation-plateau factor 0.5, patience 2, minimum 1e-6 | Norm 1.0 |

Both configurations use batch size 128, training seed 0 and validation seed 4002026. Checkpoints are selected by the full validation-set MSE; the trainer reads only the training and validation files. Training uses float32 without mixed precision. Use `--device cpu` for CPU training.

Outputs are saved under `outputs_training/<configuration>/`:

- `best.pth`: validation-selected model weights.
- `last.pt`: model, optimizer, scheduler and random states at the last completed epoch.
- `history.csv`: training/validation losses and learning rate per epoch.
- `run.json`: configuration, data identities, source hashes and environment.

Resume from the last completed epoch using the same configuration and output directory:

```bash
python scripts/train.py --config train_synthetic --resume
```

Use `--output outputs_training/my_run` for a separate run. To pause at an epoch boundary, add `--stop-after-epoch 1`, then resume without that option. The supplied paper checkpoints remain in `checkpoints/`. To evaluate your newly trained model:

```bash
python scripts/evaluate.py --config main --checkpoint outputs_training/train_synthetic/best.pth --output outputs_retrained --device cuda
python scripts/summarize.py outputs_retrained/main
```

For a TRACON model, use `--config tracon` and `outputs_training/train_tracon/best.pth`. Use the same device and software environment when resuming; CUDA training may have small numerical differences between independent runs even with the same seed.

## Parameters and Random Seeds

| File | Settings |
|---|---|
| `configs/<experiment>.json` | Dataset, clutter intensity, detection probability, realization seeds and checkpoint |
| `configs/tracker.json` | IMM-PDA models, gate, initialization and feedback coefficient |
| `configs/model.json` | InforMTP architecture |
| `ipa_ltp/streams.py` | Independent clutter, detection and candidate-ordering random streams |

The sampling interval is 6 s. The predictor receives 30 increments from 31 positions and predicts horizons 1–5 (6–30 s). Keep the supplied configurations, frozen inputs and seeds when reproducing the paper. See [reproduction details](docs/reproducibility.md) for initialization, inference seeds and metric definitions.

## Acknowledgments and License

This implementation builds on [InforMTP](https://github.com/poem-flower/InforMTP) and [Informer](https://github.com/zhouhaoyi/Informer2020). Original code and documentation use the [MIT License](LICENSE); upstream network terms are retained in [third-party notices](THIRD_PARTY_NOTICES.md). Obtain TRACON raw data from NASA under its upstream terms.
