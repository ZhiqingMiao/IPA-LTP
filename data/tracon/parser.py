import re,hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
CFG={"seed":20261008}
point_re=re.compile(r"^\s*[-+]?\d+(?:\.\d+)?\s*,")
def records(f):
 head=[];pts=[]
 for raw in f:
  line=raw.decode('latin1').rstrip('\r\n')
  if line.startswith('TRACK '):
   if head:yield head,pts
   head=[line];pts=[]
  elif head:
   if point_re.match(line) and len(line.split(','))==5:pts.append(line)
   elif not pts:head.append(line)
 if head:yield head,pts

def score(s):return int(hashlib.sha256((str(CFG['seed'])+'|'+s).encode()).hexdigest(),16)

def candidate(a,rid):
 t=a[:,4];dt=np.diff(t);dist=np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1);speed=dist/dt;v=(a[:-1,3]+a[1:,3])/2
 bad=(dt>10)|(speed>350)|(abs(speed-v)>np.maximum(40,.5*v));cuts=np.r_[0,np.flatnonzero(bad)+1,len(a)]
 spans=[(t[j-1]-t[i],i,j) for i,j in zip(cuts[:-1],cuts[1:]) if j-i>=4]
 if not spans:return None,'no_segment'
 duration,i,j=max(spans,key=lambda x:(x[0],-x[1]));seg=a[i:j]
 if duration<412:return None,'no_412s_segment_after_edge_checks'
 u=(score(rid+'|window')%2**53)/2**53;start=float(seg[0,4]+8+u*(duration-412));grid=start+np.arange(100)*4
 source_window=seg[(seg[:,4]>=start)&(seg[:,4]<=start+396)]
 med=float(np.median(source_window[:,3]))
 if not 20<=med<=260:return None,'window_source_speed_outside_bounds'
 p=PchipInterpolator(seg[:,4],seg[:,:2],axis=0,extrapolate=False);xy=p(grid);vel=p.derivative()(grid);acc=np.linalg.norm(np.diff(vel,axis=0)/4,axis=1)
 if not np.isfinite(xy).all() or not np.isfinite(vel).all():return None,'nonfinite_interpolation'
 vmax=float(np.linalg.norm(vel,axis=1).max())
 if vmax>400:return None,'interpolated_speed_gt400'
 if acc.max()>25:return None,'derived_acceleration_gt25'
 path=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum();straight=float(np.linalg.norm(xy[-1]-xy[0])/path) if path>0 else 0
 band='nearly_straight' if straight>=.97 else 'curved' if straight>=.8 else 'strongly_curved'
 # Both interpolation brackets remain in this clean segment; retain all context needed to reproduce PCHIP.
 offsets=np.searchsorted(seg[:,4],grid);bracket=seg[offsets,4]-seg[offsets-1,4];near=np.minimum(seg[offsets,4]-grid,grid-seg[offsets-1,4]);exact=np.isclose(near,0,atol=1e-8)
 row={'segment_i':int(i),'segment_j':int(j),'window_start_s':start,'source_speed_median_m_s':med,'reference_speed_median_m_s':float(np.median(np.linalg.norm(vel,axis=1))),'reference_speed_max_m_s':vmax,'derived_acceleration_max_m_s2':float(acc.max()),'straightness':straight,'morphology':band,'bad_edges_in_source':int(bad.sum()),'max_support_gap_s':float(bracket.max())}
 return (row,xy,vel,seg,bracket,near,exact),None
