"""Run frozen IPA-LTP; paths are relative to the repository, not the caller."""
from pathlib import Path
import argparse, copy, hashlib, json, sys
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import numpy as np
import torch
from ipa_ltp import streams
from ipa_ltp.online import run_track
from ipa_ltp.predictor import InformerPredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='main')
    ap.add_argument('--ids', help='Comma-separated original dataset indices; omitted means all')
    ap.add_argument('--realizations', type=int, default=5)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--output', default='outputs')
    ap.add_argument('--checkpoint', help='Optional locally trained best.pth; default uses the paper checkpoint')
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads((R/'configs'/f'{a.config}.json').read_text())
    assert 1 <= a.realizations <= cfg['realizations']
    data = dict(np.load(R/'data'/f"{cfg['dataset']}.npz", allow_pickle=False))
    ids = list(range(len(data['truth']))) if a.ids is None else list(map(int, a.ids.split(',')))
    if cfg['class_filter'] is not None:
        ids = [i for i in ids if data['classes'][i] == cfg['class_filter']]
    if not ids: raise ValueError('No selected trajectories')
    nc = json.loads((R/'configs/model.json').read_text())
    ck = R/a.checkpoint if a.checkpoint else R/'checkpoints'/cfg['checkpoint']
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    manifest = json.loads((R/'checkpoints/manifest.json').read_text())
    if not a.checkpoint:
        assert digest == manifest[cfg['checkpoint']]['sha256'], 'Checkpoint mismatch'
    if a.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    nc.update(checkpoint_path=str(ck), use_gpu=a.device=='cuda')
    net = InformerPredictor(nc, 30, 5, 2700.)
    p = json.loads((R/'configs/tracker.json').read_text())
    p['density_per_m2'] = cfg['density_level']*1e-9
    p['imm_pda'].update(pd=cfg['pd'], expected_clutter_per_frame=cfg['density_level']*160.)
    streams.ROOT_SEEDS = cfg['roots']
    dest = R/a.output/a.config
    dest.mkdir(parents=True, exist_ok=True)
    identity = dict(config=cfg, checkpoint_override=a.checkpoint, ids=ids, realizations=a.realizations, torch=torch.__version__,
                    numpy=np.__version__, device=str(net.device), checkpoint_sha256=digest,
                    data_sha256=hashlib.sha256((R/'data'/f"{cfg['dataset']}.npz").read_bytes()).hexdigest())
    if any(dest.glob('*.npz')): raise FileExistsError('Choose a new output directory; existing results are not overwritten')
    (dest/'run.json').write_text(json.dumps(identity, indent=2))
    for i in ids:
        ident = int(data['source_index'][i]) if cfg['dataset']=='TRACON' else i
        for rep in range(a.realizations):
            z = data['target'][i]
            frames, _, detected = streams.observations(z, cfg['stream'], ident, cfg['density_level'], cfg['pd'], rep)
            pred, feed = run_track(copy.deepcopy(p), frames, z[:2], net, (cfg['stream'], ident, rep))
            np.savez_compressed(dest/f'{i:04d}_{rep}.npz', predictions=pred, feed=feed,
                truth=data['truth'][i], detected=detected,
                observation_hash=hashlib.sha256(b''.join(f.tobytes() for f in frames)).hexdigest())
            print(a.config, i, rep, flush=True)
    print('Complete:', dest)


if __name__ == '__main__': main()
