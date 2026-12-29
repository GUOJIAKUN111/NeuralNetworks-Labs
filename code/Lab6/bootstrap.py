"""Paired nonparametric assessment of mean CCC, conditional on the three trained seeds."""
from pathlib import Path
import csv,numpy as np
base=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
kind='step' if (base/'extended').exists() else 'mode'
table=read(base/('extended' if kind=='step' else 'results')/'predictions.csv')
reference='8' if kind=='step' else 'mean_var'
modes=[reference]+(['1','2','4'] if kind=='step' else ['mean','mean_std'])
y=None;pred=[];names=None
for m in modes:
    stack=[]
    for seed in ('1234','2025','3407'):
        d=[r for r in table if r[kind]==m and r['seed']==seed]
        labels=np.array([[r['arousal'],r['valence']] for r in d],dtype='f').astype(float)
        if names is None:
            names=[r['clip'] for r in d];y=labels
        assert [r['clip'] for r in d]==names and len(names)==226 and np.array_equal(labels,y)
        stack.append(np.array([[r['pred_arousal'],r['pred_valence']] for r in d],dtype='f').astype(float))
    pred.append(stack)
x=np.array(pred).transpose(3,0,1,2)
def estimate(w):
    # Weights represent multiplicities of the same clips for each compared model.
    w=w.astype(float)/w.sum(axis=1,keepdims=True)
    mu=y.T[:,None,None,:]@w.T
    nu=x@w.T
    ccc=2*((x*y.T[:,None,None,:])@w.T-mu*nu)/((x*x+y.T[:,None,None,:]**2)@w.T-2*mu*nu)
    return ccc.mean((0,2))
point=estimate(np.ones((1,226)))[:,0]
rng=np.random.default_rng(2026)
boot=estimate(rng.multinomial(226,np.full(226,1/226),size=2000))
rows=[]
for i,m in enumerate(modes[1:],start=1):
    lo,hi=np.percentile(boot[0]-boot[i],[2.5,97.5])
    rows.append(dict(reference=reference,other=m,CCC_ref=point[0],CCC_other=point[i],diff=point[0]-point[i],lower=lo,upper=hi))
    print(reference,m,point[0],point[i],lo,hi)
with (base/'paired_CCC.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

