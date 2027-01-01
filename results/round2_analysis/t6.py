from weights import *
def gk(f,k): d=pp(f);return np.array([d[n][k]-I[n][k] for n in names])
fs={(l,m):f.format(m=m)+'.json' for l,f in NETS for m in 'AC'}
bl="classical__GaussBlur_s0.5__calib5.json"; bmf="classical__BM3D_s0.02__calib5.json"; wf="classical__WienerFFT_s0.01__calib5.json"
K=[(l,m) for l,_ in NETS for m in 'AC']
def fam(rows): 
    p=np.array([p_of(d) for d in rows]);q=np.array([pcw(d) for d in rows]);return holm(p),holm(q)
d1=[G[k]-blur for k in K];h1,c1=fam(d1)
s=[gk(fs[k],'ssim_al')-gk(bl,'ssim_al') for k in K];hs,cs=fam(s)
r=[gk(fs[k],'psnr_raw')-gk(bl,'psnr_raw') for k in K];hr,cr=fam(r)
T=[]
for i,k in enumerate(K): T.append([k[0],k[1],d1[i].mean(),float(h1[i]),float(cm(d1[i]).mean()),float(c1[i]),float(np.median(d1[i])),float(gk(fs[k],'ssim_al').mean()),float(hs[i]),float(gk(fs[k],'psnr_raw').mean()),float(hr[i])])
json.dump(T,open('t6.json','w'))
for t in T: print(t[0],t[1],' '.join(f'{x:+.3f}' for x in t[2:]))
for f in(bl,bmf,wf): print(f,[round(float(x),3) for x in (gap(f).mean()-blur.mean(),cm(gap(f)-blur).mean(),np.median(gap(f)-blur),gk(f,'ssim_al').mean(),gk(f,'psnr_raw').mean())])
x=[gk(fs[k],'ssim_al')-gk(bmf,'ssim_al') for k in K];a,b=fam(x);print('SSIM vs BM3D',min(v.mean() for v in x),max(v.mean() for v in x),'sig+',sum((a<.05)&(np.array([v.mean() for v in x])>0)),'sig-',sum((a<.05)&(np.array([v.mean() for v in x])<0)),'clus',(b<.05).sum())
from scipy.stats import beta
print('CI',beta.ppf(.025,55,7),beta.ppf(.975,56,6))
