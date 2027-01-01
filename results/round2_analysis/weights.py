import json,re
from pathlib import Path
import numpy as np
P=Path.home()/'mnt/physgan/loso_runs/external'
src=(Path.home()/'mnt/physgan/main_table_stats.py').read_text(encoding='utf-8')
head=src.split('L = []')[0].replace('Path(__file__).resolve().parent',"(Path.home()/'mnt/physgan')")
exec(head)
C=[np.where(FI==c)[0] for c in range(len(clusters))]
def cm(d): return np.array([d[i].mean() for i in C])
def pcw(d):
    m=cm(d); null=(S*m[None]).mean(1); return (1+np.sum(np.abs(null)>=abs(m.mean())-1e-12))/(1+len(S))
def fam_t(rows):
    a=[(l,d.mean(),p_of(d),cm(d).mean(),pcw(d),np.median(d)) for l,d in rows]
    h1=holm(np.array([x[2] for x in a]));h2=holm(np.array([x[4] for x in a]))
    for x,u,v in zip(a,h1,h2): print(f"{x[0]:20s} pair {x[1]:+.3f} pH {u:.4f}{'*' if u<.05 else ' '} | clus {x[3]:+.3f} pH {v:.4f}{'*' if v<.05 else ' '} | med {x[5]:+.3f}")
    print('sig pair',(h1<.05).sum(),'cluster',(h2<.05).sum(),'both',((h1<.05)&(h2<.05)).sum())
    return a,h1,h2
if __name__=='__main__':
    bm=gap("classical__BM3D_s0.02__calib5.json")
    print('ident-mean pair/cluster', {k:(round(v.mean(),3),round(cm(v).mean(),3)) for k,v in dict(blur=blur,wien=wien,bm3d=bm).items()})
    g=[G[(l,m)] for l,_ in NETS for m in 'AC']; print('gain range pair',sorted(round(x.mean(),2) for x in g));print('gain range clus',sorted(round(cm(x).mean(),2) for x in g))
    print('F1');fam_t([(l+' '+m,G[(l,m)]-blur) for l,_ in NETS for m in 'AC'])
    print('F2');fam_t([(l,G[(l,'C')]-G[(l,'A')]) for l,_ in NETS])
    print('F3');fam_t([(l,G[(l,'A')]-wien) for l,_ in NETS])
    print('F1 BM3D');fam_t([(l+' '+m,G[(l,m)]-bm) for l,_ in NETS for m in 'AC'])
    pool=np.mean([G[(l,'C')]-G[(l,'A')] for l,_ in NETS],axis=0);print('pooled',pool.mean(),p_of(pool),cm(pool).mean(),pcw(pool))
    print('drop salon (F1)'); k=[i for i,n in enumerate(names) if fam[n]!='salon']
    # cluster-weighted without salon
    import itertools
    rows=[];
    for l,_ in NETS:
        for m in 'AC':
            d=G[(l,m)]-blur; mm=np.delete(cm(d),clusters.index('salon')); null=(S[:,:22]*mm[None]).mean(1); rows.append((l+m,mm.mean(),(1+np.sum(np.abs(null)>=abs(mm.mean())-1e-12))/(1+len(S))))
    h=holm(np.array([r[2] for r in rows]));print([(r[0],round(r[1],2),round(float(q),3)) for r,q in zip(rows,h) if q<.05])
