"""Convert legacy AVDBParser suffixes v/a to the confirmed OMG field names. Run from the archive root."""
from pathlib import Path
import csv,numpy as np
base=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=base/'results')
folders=sorted(parser.parse_args().out.glob('OMG*'))
if not folders:raise FileNotFoundError('No OMG directories in results')
for folder in folders:
    raw=read(folder/'regression.csv')
    if 'id' in raw[0]:names={'mean':'train_mean','pred':'ridge','trees':'trees'}
    else:names={k[:-2]:k[:-2] for k in raw[0] if k.endswith('_v') and k!='true_v'}
    corrected=[]
    for r in raw:
        key=r['id'] if 'id' in r else r['audio'][5:-4]
        d={'clip':key}
        for p,m in [('true','true')]+list(names.items()):
            d[m+'_valence']=r[p+'_a'];d[m+'_arousal']=r[p+'_v']
        corrected.append(d)
    assert len(corrected)==len(set(r['clip'] for r in corrected))==226
    metrics=[]
    for m in names.values():
        for axis in ('valence','arousal'):
            err=np.array([abs(float(r['true_'+axis])-float(r[m+'_'+axis])) for r in corrected])
            metrics.append(dict(model=m,OMG=axis,hits=int((err<.1).sum()),hit_percent=(err<.1).mean()*100,MAE=err.mean(),RMSE=(err@err/len(err))**.5))
    write(folder/'regression_OMG.csv',corrected);write(folder/'regression_scores_OMG.csv',metrics)
    print(folder.name,metrics[-2:])

