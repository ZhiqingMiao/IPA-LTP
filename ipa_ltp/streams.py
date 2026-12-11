import hashlib,json
import numpy as np
ROOT_SEEDS=[20261022,20261023,20261024,20261025,20261026]
def seed(root,*keys):
    b=hashlib.sha256(json.dumps([root,*keys],separators=(',',':')).encode()).digest()
    return int.from_bytes(b[:8],'little') % (2**63-1)

def rng(root,*keys): return np.random.default_rng(seed(root,*keys))

def observations(z,dataset,tid,level,pd,realization):
    frames=[]; labels=[]; detected=[]
    root=ROOT_SEEDS[realization]
    for k,measurement in enumerate(z):
        if k<31:
            frames.append(measurement[None].copy()); labels.append(np.array([0])); detected.append(True); continue
        key=(dataset,int(tid),int(level),int(k))
        rc=rng(root,'clutter',*key)
        nc=int(rc.poisson(level*1e-9*1.6e11)) if level else 0
        clutter=rc.uniform(-200000,200000,(nc,2))
        det=bool(rng(root,'detection',dataset,int(tid),int(k)).random()<pd)
        points=np.vstack([measurement,clutter]); ids=np.arange(nc+1)
        keys=rng(root,'order',*key).random(nc+1)
        keep=ids>0 if not det else np.ones(nc+1,bool)
        order=np.argsort(keys[keep],kind='stable')
        frames.append(points[keep][order]); labels.append(ids[keep][order]); detected.append(det)
    return frames,labels,np.array(detected)
