import json
from pathlib import Path
import numpy as np
H=Path.home()/'mnt';P=json.load(open(H/'physgan/loso_runs/external/pairs.json',encoding='utf-8'))['pairs'];N=512*640
rows=[]
for p in P:
    r=[p['name']]
    for k in('path_150k','path_180k'):
        f=str(H/'new'/p[k].split('\\')[-1]); m=np.fromfile(f,np.uint16,count=N*2); a=m[:N]; b=m[N:2*N]; M=int(a.max()); c=float((a==M).mean()); T=Path(f).stat().st_size/2/N
        r+= [int(a.min()),int(np.median(a)),int(np.percentile(a,99)),M,round(c,4),round(float((a>=0.98*M).mean()),4),round(float((a[a==M]==b[a==M]).mean()),2),round(T,2)]
    rows.append(r)
print('name | 150K: min med p99 max frac==max frac>=.98max stayAtMax T | 180K same')
for r in rows: print(r)
