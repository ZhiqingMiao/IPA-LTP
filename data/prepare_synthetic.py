"""Rebuild the fixed synthetic training and validation inputs."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import numpy as np
from synthetic_generator import generate_tracks


def digest(truth, target):
    return hashlib.sha256(truth.tobytes() + target.tobytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root/'data/synthetic_generation_config.json').read_text())
    args = SimpleNamespace(**cfg)
    # Preserve the original random sequence and float32 residual rescaling.
    args.measurement_noise_mode = 'class_xy'
    args.large_sigma_z, args.small_sigma_z = 400., 1200.
    rng = np.random.default_rng(cfg['seed'])
    outputs = [root/'data'/f'synthetic_{s}.npz' for s in ['train', 'validation']]
    if any(p.exists() for p in outputs):
        raise FileExistsError('Training data already exist; keep or relocate them before regeneration')
    for split, count, dest in zip(['train','validation'], [4800,600], outputs):
        raw = generate_tracks(count, 300, rng, args)
        truth = raw['X'][:,:,:2].copy()
        target = raw['Z_Cart'].copy()
        high = raw['track_sigma_z'].ravel() == 1200
        target[high] = (truth[high].astype(np.float64) +
                       (target[high].astype(np.float64)-truth[high].astype(np.float64))/3.).astype(np.float32)
        expected = json.loads((root/'configs/train_synthetic.json').read_text())[split+'_sha256']
        if digest(truth, target) != expected:
            raise RuntimeError(f'{split} arrays differ from the paper inputs; check NumPy and generator versions')
        np.savez_compressed(dest, truth=truth, target=target,
                            classes=raw['target_class'].ravel(), ids=np.arange(count))
        print('Saved', dest, flush=True)


if __name__ == '__main__': main()
