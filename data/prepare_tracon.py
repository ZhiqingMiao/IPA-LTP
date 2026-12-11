"""Rebuild the paper's TRACON inputs from user-obtained NASA archives."""
from pathlib import Path
import argparse, csv, hashlib, json, zipfile
import numpy as np
from tracon.parser import records, candidate


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw-dir',type=Path,required=True)
    ap.add_argument('--split',choices=['test','validation','train'],default='test')
    ap.add_argument('--output',type=Path)
    a=ap.parse_args()
    here=Path(__file__).resolve().parent
    rows=list(csv.DictReader((here/'tracon/selection.csv').open(encoding='utf-8-sig')))
    selected=[r for r in rows if r['main_split']==a.split]
    chosen={r['record_id']:r for r in selected}
    sources={r['source'] for r in selected}
    manifest=json.loads((here/'tracon/downloads.json').read_text())
    packed={}
    for item in manifest:
        path=a.raw_dir/item['file']
        if not path.exists(): raise FileNotFoundError(f"Obtain {item['url']} and place it at {path}")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'], path
        with zipfile.ZipFile(path) as archive:
            for name in sorted(set(archive.namelist())&sources):
                with archive.open(name) as f:
                    for head,pts in records(f):
                        rid=name+'|'+head[0]
                        if rid not in chosen:continue
                        raw=np.fromstring(','.join(pts),sep=',').reshape(-1,5)
                        assert hashlib.sha256(raw.astype('<f8').tobytes()).hexdigest()==chosen[rid]['point_hash']
                        res,reason=candidate(raw,rid)
                        assert reason is None and abs(res[0]['window_start_s']-float(chosen[rid]['window_start_s']))<1e-9
                        # Paper reference coordinates translate the source radar origin.
                        xy=res[1]+80000.
                        packed[rid]=np.stack([np.interp(np.arange(0,397,6),np.arange(100)*4,xy[:,j]) for j in range(2)],axis=-1)
        print(item['file'], len(packed), '/', len(selected),flush=True)
    assert len(packed)==len(selected)
    truth=[];target=[]
    for row in selected:
        rid=row['record_id'];p=packed[rid]
        seed=int.from_bytes(hashlib.sha256(('TRACON-U400-v1|'+rid).encode()).digest()[:8],'big')
        noise=np.random.default_rng(seed).normal(0,400,(67,2))
        truth.append(p.astype(np.float32));target.append((p+noise).astype(np.float32))
    dest=a.output or here/('TRACON.npz' if a.split=='test' else f'TRACON_{a.split}.npz')
    if dest.exists():raise FileExistsError(dest)
    np.savez_compressed(dest,truth=np.array(truth),target=np.array(target),
        source_index=np.array([int(r['sample_index']) for r in selected]),
        record_id=np.array([r['record_id'] for r in selected]),time_s=np.arange(0,397,6))
    print('Saved',dest)


if __name__=='__main__': main()
