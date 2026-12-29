import numpy as np, csv
from types import SimpleNamespace
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metadata(cache,split):
    with (cache/(split+'.csv')).open(encoding='utf8') as f:
        frames, names, y, hashes = [], [], [], set()
        for row in csv.DictReader(f):
            frames.append(row['frame'])
            names.append(row['clip'])
            y.append((float(row['valence']),float(row['arousal'])))
            hashes.add(row['pixel_hash'])
    labels = np.asarray(y,dtype=np.float32)
    assert np.isfinite(labels).all() and len(set(frames))==len(frames)
    keys, starts, ind, counts = np.unique(names,return_index=True,return_inverse=True,return_counts=True)
    order = np.argsort(starts)
    keys, starts, counts, ind = keys[order], starts[order], counts[order], np.argsort(order)[ind]
    assert np.all(ind[1:]>=ind[:-1]) and np.array_equal(labels[starts][ind],labels)
    return SimpleNamespace(frames=frames,keys=keys,starts=starts,ids=ind,counts=counts,
                           y=labels,truth=labels[starts],hashes=hashes)


def scores(name,level,y,pred):
    rows=[]
    for k,axis in enumerate(('V','A')):
        a,b=y[:,k].astype(float),pred[:,k].astype(float)
        diff=np.abs(a-b)
        coef=2*np.mean((a-a.mean())*(b-b.mean()))/(a.var()+b.var()+(a.mean()-b.mean())**2)
        hits=int((abs(y[:,k]-pred[:,k])<.1).sum())
        rows.append(dict(model=name,level=level,axis=axis,n=len(a),hits=hits,
                         percent=100*hits/len(a),MAE=diff.mean(),RMSE=np.sqrt(np.mean(diff**2)),CCC=coef))
    return rows


