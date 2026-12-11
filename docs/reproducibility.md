# Reproduction Protocol

## Random Streams


`ipa_ltp/streams.py` defines the exact seed function: SHA-256 of compact JSON `[root, *keys]`, first 8 digest bytes interpreted little-endian, modulo `2**63-1`. NumPy uses `default_rng` (PCG64).

- Ordinary roots: 20261022, 20261023, 20261024, 20261025, 20261026.
- Duration-shift/control roots: 202610251701 through 202610251705.
- Clutter: `(root, 'clutter', dataset_stream, trajectory_id, intensity_level, scan)`.
- Detection: `(root, 'detection', dataset_stream, trajectory_id, scan)`.
- Candidate ordering: `(root, 'order', dataset_stream, trajectory_id, intensity_level, scan)`; stable argsort; absent target removed without changing remaining keys.
- Sparse attention: `torch.manual_seed(seed(20261021, 'inference', dataset_stream, trajectory_id, realization, scan))` before every network call, even in evaluation mode.
- TRACON uses original 6000-pool `source_index`, not the row number within the test split. Stream name: `TRACON_U400_TEST`.
- Duration and control share stream name `duration_paired`.


Synthetic truth and target-originated noisy measurements are supplied as frozen NPZ inputs. Target noise is shared across realizations. The original generation seed is 0; high-maneuverability residuals were rescaled from 1200 m to 400 m with float32 rounding. Resampling noise directly need not be bitwise identical. Generator sources document construction; exact evaluation uses the archived arrays.


## Initialization and Metrics

Scans are zero-indexed. Scans 0–30 provide known-source noisy measurements. Initialize at scan 1 from the first two measurements; confirmed updates start at 2, first network call at 30, first feedback at 31. Thereafter the online tracker receives only candidate coordinates. Evaluation origins: `31 .. frame_count-6`, inclusive; horizons 0–5. Synthetic frames: 300; TRACON: 67. Prediction interval: 6 s.

Per-horizon raw RMSE = sqrt(mean(error²)); bounded RMSE = sqrt(mean(min(error,5000)²)). Compute each per trajectory and realization, average realizations inside a trajectory, then report sample SD (ddof=1) across trajectories. Mean prediction RMSE is mean(h1,…,h5), not a pooled RMSE. Persistent exceedance means at least three consecutive evaluated h0 errors >5000 m. P99 pools current-position errors across tracks/frames within each realization, then averages the five quantiles. No failed runs are removed.

`--ids` selects original dataset indices, not a new renumbering. All stored seeds and observation ordering remain unchanged. Partial runs cannot be reported as full-paper results. CPU/CUDA differences may be amplified by feedback; compare matching hardware/software for exact reproduction.



## Model and Input Files

The two checkpoints are validation-selected frozen weights without optimizer state. The TRACON checkpoint was trained independently in that domain. Checkpoint hashes are checked before evaluation; data hashes, software versions and selected runs are recorded. Reference summaries cover IPA-LTP only.