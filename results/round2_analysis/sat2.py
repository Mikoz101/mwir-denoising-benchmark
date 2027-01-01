import json
from pathlib import Path
import numpy as np
H=Path.home()/'mnt';N=512*640;D=H/'new'
def rep(f,h=0):
    m=np.fromfile(str(f),np.uint16); T=m.size//N; a=m[:T*N].reshape(T,-1); idx=sorted(set([0,T//3,T//2,T-1]))
    print(Path(f).name,'T',T,'rem',m.size-T*N,[(int(a[i].min()),int(a[i].max()),'lo%.4f'%(a[i]==a[i].min()).mean(),'hi%.4f'%(a[i]==a[i].max()).mean(),'uniq',len(np.unique(a[i])),'step',int(np.median(np.diff(np.unique(a[i]))))) for i in idx])
for n in ['house_12','house_11','salon_2','bicycle','outside_5','view_100','view_105','view_110','view_122','stool','court_10','kitchen']:
    p=next(q for q in json.load(open(H/'physgan/loso_runs/external/pairs.json',encoding='utf-8'))['pairs'] if q['name']==n)
    for k in('path_150k','path_180k'): rep(D/p[k].split('\\')[-1])
print('--- fine-tuning')
for f in sorted(D.glob('*nuc_bpr*'))+sorted(D.glob('2021*')): rep(f)
