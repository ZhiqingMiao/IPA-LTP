from pathlib import Path
import argparse, json
import numpy as np


def summarize(folder):
    folder = Path(folder)
    meta = json.loads((folder/'run.json').read_text())
    raw, bounded, errors = [], [], []
    persistent = 0
    for tid in meta['ids']:
        tr, tb = [], []
        for rep in range(meta['realizations']):
            with np.load(folder/f'{tid:04d}_{rep}.npz') as z:
                origins = np.arange(31, len(z['truth'])-5)
                e = np.linalg.norm(z['predictions'][origins]-z['truth'][origins[:,None]+np.arange(6)], axis=-1)
            assert np.isfinite(e).all()
            tr.append(np.sqrt(np.mean(e**2, axis=0)))
            tb.append(np.sqrt(np.mean(np.minimum(e,5000)**2, axis=0)))
            errors.append((rep,e[:,0]))
            exceed = e[:,0]>5000
            persistent += int(np.any(np.convolve(exceed.astype(int), np.ones(3,dtype=int), 'valid')>=3))
        raw.append(np.mean(tr,axis=0));bounded.append(np.mean(tb,axis=0))
    result = dict(trajectories=len(raw), runs=len(errors), persistent_exceedance_runs=persistent,
        percentage_exceedance_frames=float(100*np.mean(np.concatenate([x for _,x in errors])>5000)),
        p99_m=float(np.mean([np.quantile(np.concatenate([e for r,e in errors if r==rep]),.99) for rep in range(meta['realizations'])])))
    for name,v in [('raw',raw),('bounded',bounded)]:
        v=np.array(v);v=np.column_stack([v,v[:,1:].mean(axis=1)])
        result[name]={'columns':['h0','h1','h2','h3','h4','h5','mean_h1_h5'], 'mean_m':v.mean(0).tolist(),
                      'trajectory_sample_sd_m':v.std(0,ddof=1).tolist() if len(v)>1 else [None]*7}
    (folder/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');summarize(p.parse_args().folder)
