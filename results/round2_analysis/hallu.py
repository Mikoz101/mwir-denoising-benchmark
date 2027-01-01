"""Sensitivity of the spurious-structure proxy (Reviewer 2, concern 6). Plan fixed before running:
thresholds 0.04-0.12 at smoothing 1.5 px; smoothing 1.0/2.5 px at 0.08; displacement handling: none, DIS (paper), DIS capped at 2 px, Farneback.
Negative controls: a second 180 K frame of the same recording (independent temporal noise), shifts, smooth warp, blur.
Positive controls: 20 injected Gaussian blobs, sigma 2-4 px, amplitudes 0.05-0.30."""
import sys,json,os
from pathlib import Path
import numpy as np,cv2
H=Path.home()/'mnt'; sys.path.insert(0,str(H/'physgan')); sys.dont_write_bytecode=True
import reference_diagnostics as RD
cv2.setNumThreads(1)
pairs={p['name']:p for p in json.load(open(H/'physgan/loso_runs/external/pairs.json',encoding='utf-8'))['pairs']}
CH=RD.CROP
to8=lambda v:(np.clip(v,0,1)*255).astype(np.uint8)
DIS=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
gx,gy=np.meshgrid(np.arange(640-2*CH,dtype=np.float32),np.arange(512-2*CH,dtype=np.float32))
def warp(o,f): return cv2.remap(o,gx+f[...,0],gy+f[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
def variants(o,x):
    f=DIS.calc(to8(x),to8(o),None); m=np.hypot(f[...,0],f[...,1]); s=np.minimum(1,2/np.maximum(m,1e-6))[...,None]
    fb=cv2.calcOpticalFlowFarneback(to8(x),to8(o),None,.5,4,21,3,7,1.5,0)
    return {'none':o,'dis':warp(o,f),'cap2':warp(o,(f*s).astype(np.float32)),'farn':warp(o,fb)},float(np.percentile(m,99))
CFG=[(1.5,t) for t in(.04,.06,.08,.10,.12)]+[(1.0,.08),(2.5,.08)]
SM=lambda v,s:cv2.GaussianBlur(v.astype(np.float32),(0,0),s)
def png(d,n):
    im=cv2.imdecode(np.fromfile(str(H/'out'/d/f'{n}.png'),np.uint8),cv2.IMREAD_UNCHANGED).astype(np.float32)
    im=im.mean(2) if im.ndim==3 else im
    return im/(65535. if im.max()>255 else 255.)
GEN={'ResShift-S A 1-step':'diffirS_A_c5_finetune_onestep','ResShift-S C 1-step':'diffirS_C_c5_finetune_onestep','twin A':'diffirS_A_reg_c5_finetune_reg','twin C':'diffirS_C_reg_c5_finetune_reg','DifIISR A':'difiisr_x1_ft_A_c5','DifIISR C':'difiisr_x1_ft_C_c5','DiffBIR':'diffbir_all'}
def blobs(x,amp,rng,k=20):
    sig=np.zeros_like(x)
    yy,xx=np.ogrid[:x.shape[0],:x.shape[1]]
    for _ in range(k):
        cy,cx=rng.integers(30,x.shape[0]-30),rng.integers(30,x.shape[1]-30);s=rng.uniform(2,4)
        sig+=(amp*np.sign(rng.normal())*np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*s*s))).astype(np.float32)
    return np.clip(x+sig,0,1),sig
def frame2(p,x):
    N=512*640; mm=np.fromfile(str(H/'new'/p['path_180k'].split('\\')[-1]),np.uint16); T=mm.size//N; mm=mm[:T*N].reshape(T,512,640)
    pr=lambda i:RD.display_to_01(RD.fast_bpr(mm[i].astype(np.float32)/5.5)-RD.DC_OFFSET)
    i0=int(np.argmin([np.abs(pr(i)-x).mean() for i in (0,T//2)])); return pr(T-1 if i0==0 else 0)
def run(n):
    z=np.load(H/'ref'/f'{n}.npz',allow_pickle=True); X=z['x'].astype(np.float32); gt=z['gt'].astype(np.float32)
    g=RD.crop(RD.shift_image(gt,float(z['dx']),float(z['dy']))); x=RD.crop(X).copy(); a,b=RD.affine_fit(x,g)
    rng=np.random.default_rng(abs(hash(n))%1 + sum(map(ord,n)))
    R={}
    def score(lab,O):
        o=RD.crop(np.clip(O.astype(np.float32),0,1)).copy(); V,fm=variants(o,x); r={'flow99':fm}
        for s,t in CFG:
            sx,sg=SM(x,s),SM(g,s)
            for k,v in V.items():
                so=SM(v,s); r[f'{k}|{s}|{t}']=1e6*float(((np.abs(a*so+b-sg)>t)&(np.abs(so-sx)>t)).mean())
        R[lab]=r
    score('identity',X); score('shift 0.5 px',RD.shift_image(X,.5,0)); score('shift 1 px',np.roll(X,1,1)); score('blur 1 px',cv2.GaussianBlur(X,(0,0),1.))
    score('second 180 K frame',frame2(pairs[n],X))
    f=[cv2.resize(rng.normal(0,1,(8,10)).astype(np.float32),(640,512),interpolation=cv2.INTER_CUBIC) for _ in 'ab']; f=[v/np.abs(v).max() for v in f]
    G=np.meshgrid(np.arange(640,dtype=np.float32),np.arange(512,dtype=np.float32)); score('smooth warp',cv2.remap(X,G[0]+f[0],G[1]+f[1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT))
    for amp in(.05,.1,.2,.3):
        y,sig=blobs(X,amp,rng); score(f'blobs {amp}',y)
        for s,t in CFG: R[f'blobs {amp}'][f'inj|{s}|{t}']=1e6*float((np.abs(SM(RD.crop(sig),s))>t).mean())
    for l,d in GEN.items(): score(l,png(d,n))
    json.dump(R,open(Path.home()/'w/h'/f'{n}.json','w'))
if __name__=='__main__':
    from multiprocessing import Pool
    import time; t0=time.time(); todo=[n for n in pairs if not (Path.home()/'w/h'/f'{n}.json').exists()]
    with Pool(4) as P:
        for i,_ in enumerate(P.imap_unordered(run,todo)):
            if time.time()-t0>140: P.terminate(); break
    print(len(list((Path.home()/'w/h').glob('*.json'))))
