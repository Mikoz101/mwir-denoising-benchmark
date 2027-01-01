import json,sys,os
from pathlib import Path
import numpy as np
sys.path.insert(0,os.path.expanduser('~/w')); from weights import *
D={n:json.load(open(Path.home()/'w/h'/f'{n}.json')) for n in names}
labs=list(D[names[0]]); T=[(1.5,t) for t in(.04,.06,.08,.10,.12)]+[(1.0,.08),(2.5,.08)]
v=lambda l,k:np.array([D[n][l][k] for n in names])
for w in('dis','none','cap2','farn'):
    print('\nFLOW',w,' median [mean] ppm;',T)
    for l in labs: print(f'{l:22s}',' '.join(f"{np.median(v(l,f'{w}|{s}|{t}')):7.0f}[{v(l,f'{w}|{s}|{t}').mean():7.0f}]" for s,t in T), f" flow99 {np.median(v(l,'flow99')):.1f}")
print('\nrecall median (pairs with injected>thr)')
for w in('dis','none','cap2'):
    for a in(.05,.1,.2,.3):
        o=[]
        for s,t in T:
            i=v(f'blobs {a}',f'inj|{s}|{t}'); x=v(f'blobs {a}',f'{w}|{s}|{t}'); k=i>0; o.append(f'{np.median(x[k]/i[k]):.2f}({k.sum()})' if k.sum() else 'nan')
        print(w,a,o)
print('\nmatched tests: ResShift 1-step minus twin; cluster sign flip on log10(ppm+1) & pairs higher')
for m in 'AC':
    for w in('dis','none','cap2','farn'):
        r=[]
        for s,t in T:
            k=f'{w}|{s}|{t}'; d=np.log10(v(f'ResShift-S {m} 1-step',k)+1)-np.log10(v(f'twin {m}',k)+1); r.append((round(d.mean(),2),round(float(p_of(d)),4),int((d>0).sum()),int((d<0).sum())))
        print(m,w,r)
print('\nzero-share: pairs with 0 ppm, dis 1.5 .08',{l:int((v(l,'dis|1.5|0.08')==0).sum()) for l in labs})
print('zero-share at .04',{l:int((v(l,'dis|1.5|0.04')==0).sum()) for l in labs})
