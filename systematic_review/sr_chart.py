"""Semi-automatic data charting of included records from title+abstract (regex, documented). Output: included_charted.csv + stats."""
import json,re,csv,collections
R=json.load(open('screened_all.json',encoding='utf-8'))
INC=[r for r in R if r['dec']=='I']
P=lambda s: re.compile(s,re.I)
TASK={'super-resolution':P(r'super[- ]?resolution|\bSR\b|upscal|upsampl|high[- ]resolution reconstruction'),
      'denoising':P(r'denois|noise (removal|reduction|suppression)'),
      'NUC/destriping/FPN':P(r'non[- ]?uniformity|\bNUC\b|destrip|stripe|fixed[- ]pattern|\bFPN\b'),
      'deblurring/deturbulence':P(r'deblur|blur|turbulen|defocus|deconvol'),
      'contrast/detail/low-light enhancement':P(r'contrast|detail enhancement|low[- ]light|dynamic range|tone mapping|visibility|dehaz'),
      'other restoration':P(r'inpaint|cloud removal|radiation correction|self-radiation|cold reflection|computational imaging|metalens')}
FAM={'diffusion':P(r'diffusion model|denoising diffusion|\bDDPM\b|score-based|flow matching|diffusion prior|diffusion framework|latent diffusion'),
     'transformer':P(r'transformer|swin|\bViT\b|self-attention|\bformer\b|former\b'),
     'mamba/SSM':P(r'mamba|state[- ]space|RWKV'),
     'GAN':P(r'\bGANs?\b|adversarial|CycleGAN|ESRGAN|SRGAN|WGAN'),
     'deep unfolding/model-based':P(r'unfold|plug[- ]and[- ]play|deep image prior|model-based deep')}
GUIDE=P(r'guided|visible[- ]image[- ]assist|RGB[- ]guided|cross-modal|multi-?modal|visible light|reference-based')
BAND={'MWIR':P(r'MWIR|mid[- ]?wave|3[-–]5 ?μ?m'),'LWIR/uncooled':P(r'LWIR|long[- ]?wave|uncooled|microbolometer|8[-–]1[24] ?μ?m'),
      'satellite/airborne TIR':P(r'satellite|remote sensing|landsat|on-orbit|airborne|UAV|drone')}
SYN=P(r'synthe|simulat|bicubic|downsampl|degradation model|degraded artificially|added noise|gaussian noise')
REALP=P(r'real[- ]world|real paired|captured|acquired|collected|real infrared|real thermal|real data|our own dataset|self-built')
UNSUP=P(r'unsupervised|self-supervised|zero-shot|unpaired|blind-spot|noise2|without (clean|ground)')
FR=P(r'\bPSNR\b|\bSSIM\b'); NR=P(r'NIQE|BRISQUE|\bPI\b|LPIPS|no-reference|perceptual index|MUSIQ|PIQE')
TASKB=P(r'\bmAP\b|detection (accuracy|performance)|downstream|segmentation accuracy|tracking accuracy|recognition accuracy|improv\w+ (the )?detection')
CODE=P(r'github|code (is|will be) (publicly )?available|publicly available at|source code')
rows=[]
for r in INC:
    t=(r['title'] or '')+' . '+(r['abstract'] or '')
    d=dict(idx=r['idx'],year=r['year'],type=r['type'],venue=r['venue'],doi=r.get('doi'),title=r['title'],has_abstract=bool(r['abstract']))
    d['tasks']=';'.join(k for k,p in TASK.items() if p.search(t)) or 'enhancement (general)'
    fams=[k for k,p in FAM.items() if p.search(t)]
    d['family']=';'.join(fams) if fams else 'CNN/other DL'
    d['guided']=bool(GUIDE.search(t))
    d['band']=';'.join(k for k,p in BAND.items() if p.search(t)) or 'thermal (band not stated)'
    d['synthetic']=bool(SYN.search(t)); d['real_data']=bool(REALP.search(t)); d['unsup']=bool(UNSUP.search(t))
    d['FR_metrics']=bool(FR.search(t)); d['NR_metrics']=bool(NR.search(t)); d['task_eval']=bool(TASKB.search(t)); d['code']=bool(CODE.search(t))
    rows.append(d)
with open('included_charted.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
n=len(rows); wa=[x for x in rows if x['has_abstract']]
print('INCLUDED',n,' with abstract',len(wa))
yrs=collections.Counter(x['year'] for x in rows); print('by year',sorted(yrs.items()))
def cnt(field,sub=rows):
    c=collections.Counter(); [c.update(x[field].split(';')) for x in sub]; return c.most_common()
print('tasks',cnt('tasks')); print('family',cnt('family')); print('band',cnt('band'))
for k in ['guided','synthetic','real_data','unsup','FR_metrics','NR_metrics','task_eval','code']:
    print(f'{k:<10} {sum(x[k] for x in wa)}/{len(wa)} ({100*sum(x[k] for x in wa)/len(wa):.0f}% of records with abstract)')
# family by period
per=lambda y: '2016-19' if y<=2019 else '2020-22' if y<=2022 else '2023-24' if y<=2024 else '2025-26'
tab=collections.defaultdict(collections.Counter)
for x in rows:
    for f in x['family'].split(';'): tab[per(x['year'])][f]+=1
for p in ['2016-19','2020-22','2023-24','2025-26']: print(p, sum(1 for x in rows if per(x['year'])==p), dict(tab[p]))
