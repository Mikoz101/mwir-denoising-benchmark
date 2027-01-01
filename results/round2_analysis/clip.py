"""Percentile clipping and hot anomalies (Reviewer 2, concern 2)."""
import sys,json
from pathlib import Path
import numpy as np,cv2
H=Path.home()/'mnt'; sys.path.insert(0,str(H/'physgan')); sys.dont_write_bytecode=True
import reference_diagnostics as RD
P=json.load(open(H/'physgan/loso_runs/external/pairs.json',encoding='utf-8'))['pairs']
N=512*640
def one(p):
    ld=lambda k:(lambda m:m[:m.size//N*N].reshape(-1,512,640))(np.fromfile(str(H/'new'/p[k].split('\\')[-1]),np.uint16))
    a,b=ld('path_150k'),ld('path_180k')
    ref=a[:min(len(a),100)].astype(np.float32).mean(0)/15; f=b[0].astype(np.float32)/5.5; med=RD.fast_bpr(f)
    lo,hi=np.percentile(ref,[.5,99.5]); r=hi-lo; d={'name':p['name'],'fam':p['family'],'satref':float((a[0]>=8191).mean()),'sat180':float((b[0]>=8191).mean())}
    # reference: low-pass 3x3 median to ignore isolated pixels when measuring headroom
    rm=cv2.medianBlur(ref,3); d['head_max']=float((rm.max()-hi)/r); d['head_999']=float((np.percentile(rm,99.9)-hi)/r)
    over=(rm>hi).astype(np.uint8); n,l,s,c=cv2.connectedComponentsWithStats(over); d['n_obj']=int((s[1:,4]>=9).sum())
    d['above_1.5r']=float((rm>lo+1.5*r).mean())
    # injected hot spots: recovered peak contrast after front end (median, then clip), background tile centre
    vl,vh=np.percentile(med-RD.DC_OFFSET,[.5,99.5]); R=vh-vl; rng=np.random.default_rng(1)
    for s in(.5,.7,1.,1.5,2.,3.):
        for amp in(.25,1.,2.):
            g1,g2=[],[]
            y=f.copy(); pos=[]
            for i in range(12):
                cy,cx=int(rng.integers(30,480)),int(rng.integers(30,610)); pos.append((cy,cx)); yy,xx=np.mgrid[cy-15:cy+16,cx-15:cx+16]; y[cy-15:cy+16,cx-15:cx+16]+=amp*R*np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*s*s))
            m2=RD.fast_bpr(y); q=np.percentile(m2-RD.DC_OFFSET,[.5,99.5]); st=RD.apply_stretch(m2-RD.DC_OFFSET,q)*(q[1]-q[0]); s0=RD.apply_stretch(med-RD.DC_OFFSET,q)*(q[1]-q[0])
            for cy,cx in pos: g1.append((m2[cy,cx]-med[cy,cx])/(amp*R)); g2.append((st[cy,cx]-s0[cy,cx])/(amp*R))
            d[f'med|{s}|{amp}']=float(np.median(g1)); d[f'clip|{s}|{amp}']=float(np.median(g2))
    return d
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as Q: R=list(Q.imap_unordered(one,P))
    json.dump(R,open(Path.home()/'w/clip.json','w'))
    g=lambda k:np.array([x[k] for x in R])
    for k in('satref','sat180','head_max','head_999','n_obj','above_1.5r'): v=g(k); print(k,'med %.4f p10 %.4f p90 %.4f max %.4f mean %.4f'%(np.median(v),*np.percentile(v,[10,90]),v.max(),v.mean()))
    print('head_max>0.5:',(g('head_max')>.5).sum(),'>1',(g('head_max')>1).sum())
    for s in(.5,.7,1.,1.5,2.,3.): print('sigma',s,{a:(round(np.median(g(f'med|{s}|{a}')),2),round(np.median(g(f'clip|{s}|{a}')),2)) for a in(.25,1.,2.)})
