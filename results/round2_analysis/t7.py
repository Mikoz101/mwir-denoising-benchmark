import json,sys,os
from pathlib import Path
import numpy as np
D=[json.load(open(p)) for p in (Path.home()/'w/h').glob('*.json')]
m=lambda l,k:float(np.median([d[l][k] for d in D]))
L=[('Input shifted by 1 px','shift 1 px'),('Input blurred (1 px)','blur 1 px'),('Second 180 K frame','second 180 K frame'),('Input + 20 blobs, 10%','blobs 0.1'),('Input + 20 blobs, 20%','blobs 0.2'),('Regression twin, A','twin A'),('Regression twin, C','twin C'),('ResShift-S, A','ResShift-S A 1-step'),('ResShift-S, C','ResShift-S C 1-step'),('DifIISR, A','DifIISR A'),('DifIISR, C','DifIISR C'),('DiffBIR','DiffBIR')]
json.dump([[a,[m(b,f'dis|1.5|{t}') for t in(.04,.06,.08,.1,.12)]+[m(b,'none|1.5|0.08')]] for a,b in L],open('t7.json','w')); print(open('t7.json').read())
