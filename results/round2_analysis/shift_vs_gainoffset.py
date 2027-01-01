import sys,glob,os,json
import numpy as np,cv2
H=os.path.expanduser('~/mnt/'); sys.path.insert(0,H+'physgan')
import reference_diagnostics as RD
S=[];R={}
outs={'reg_A':'diffirS_A_reg_c5_finetune_reg','reg_C':'diffirS_C_reg_c5_finetune_reg','resshift1_A':'diffirS_A_c5_finetune_onestep','resshift1_C':'diffirS_C_c5_finetune_onestep'}
ident={}
for f in sorted(glob.glob(H+'ref/*.npz')):
    z=np.load(f,allow_pickle=True);n=os.path.basename(f)[:-4]
    x=z['x'].astype(np.float32);gt=z['gt'].astype(np.float32);dx,dy=float(z['dx']),float(z['dy'])
    S.append(np.hypot(dx,dy)); fam=str(z['family'])
    M={'input':x,'blur0.5':cv2.GaussianBlur(x,(0,0),0.5),'blur1.0':cv2.GaussianBlur(x,(0,0),1.0)}
    for k,d in outs.items():
        q=H+f'out/{d}/{n}.png'
        if os.path.exists(q):
            im=cv2.imread(q,-1).astype(np.float32); im=im.mean(2) if im.ndim==3 else im
            M[k]=im/(65535. if im.max()>255 else 255.)
    c=RD.crop
    for k,o in M.items():
        if o.shape!=gt.shape: continue
        o=np.clip(o,0,1);g0=c(gt);g1=c(RD.shift_image(gt,dx,dy));oo=c(o)
        def fit(o,g):
            a,b=RD.affine_fit(o,g);return RD.psnr(np.clip(a*o+b,0,1),g)
        R.setdefault(k,{})[n]=(RD.psnr(o,gt),RD.psnr(oo,g0),RD.psnr(oo,g1),fit(oo,g0),fit(oo,g1),fam)
S=np.array(S);print('n',len(S),'shift px median %.2f p90 %.2f max %.2f; >0.5px %d; >1px %d'%(np.median(S),np.percentile(S,90),S.max(),(S>.5).sum(),(S>1).sum()))
print('cols: raw(as in paper) | raw cropped | shift only | gain/offset only | both')
for k in R:
    a=np.array([v[:5] for v in R[k].values()]);b=np.array([R['blur0.5'][n][:5] for n in R[k]]);i=np.array([R['input'][n][:5] for n in R[k]])
    print(f'{k:12s} n={len(a)} abs',np.round(a.mean(0),2),' vs input',np.round((a-i).mean(0),3),' vs blur0.5',np.round((a-b).mean(0),3))
