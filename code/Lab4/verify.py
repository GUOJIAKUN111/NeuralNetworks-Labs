"""Independent check of both levels, the source split, and optionally a fresh inference."""
import argparse, csv
from pathlib import Path
import numpy as np


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows],dtype=np.float32)


def compute(x,y):
    delta=np.abs(x-y)
    x,y=x.astype(float),y.astype(float)
    cov=np.cov(x,y,bias=True)
    ccc=2*cov[0,1]/(cov.trace()+(x.mean()-y.mean())**2)
    return dict(n=len(y),hits=int((delta<.1).sum()),percent=100*np.mean(delta<.1),
                MAE=np.mean(abs(x-y)),RMSE=np.mean((x-y)**2)**.5,CCC=ccc)


def check(result,repeat=None):
    frames=read(result/'frame_predictions.csv')
    clips=read(result/'clip_predictions.csv')
    train=read(result/'train_clips.csv')
    valid=read(result/'valid_clips.csv')
    audit=read(Path('results/source_check.csv'))
    assert len(train)==1954 and len(valid)==len(clips)==226
    assert sum(int(r['n']) for r in train)==355135
    assert len(frames)==len({r['key'] for r in frames})==42956
    assert [r['clip'] for r in train+valid]==[r['clip'] for r in audit]
    assert max(float(r['max_error']) for r in audit)<1e-6
    known={r['source'] for r in audit if r['split']=='train'}
    unseen=np.array([r['source'] not in known for r in audit if r['split']=='valid'])
    assert unseen.sum()==101
    counts=np.array([int(r['n']) for r in valid])
    assert [r['key'] for r in clips]==[r['clip'] for r in valid]
    assert [r['key'].rsplit('/',1)[0] for r in frames]==list(np.repeat([r['clip'] for r in valid],counts))
    weights=column(train,'n').astype(float)
    for col in ('V','A'):
        np.testing.assert_array_equal(column(frames,col),np.repeat(column(valid,col),counts))
        np.testing.assert_array_equal(column(clips,col),column(valid,col))
        np.testing.assert_allclose(column(frames,'Mean_'+col),np.average(column(train,col),weights=weights),atol=1e-7)
    for key in list(frames[0])[3:]:
        chunks=np.split(column(frames,key).astype(float),counts.cumsum()[:-1])
        np.testing.assert_allclose([arr.mean() for arr in chunks],column(clips,key),atol=1e-7)
    original={(r['model'],r['level'],r['axis']):r for r in read(result/'metrics.csv')}
    assert len(original)==12
    rows=[]
    for level,items,mask in [('frame',frames,None),('clip',clips,None),('unseen_link',clips,unseen),('shared_link',clips,~unseen)]:
        for name in ('Mean','MSE','CCC'):
            for k,axis in [('A','Valence'),('V','Arousal')]:
                y=column(items,k)
                x=column(items,name+'_'+k)
                row=compute(x,y) if mask is None else compute(x[mask],y[mask])
                if mask is None:
                    ref=original[name,level,k]
                    for metric,v in row.items():
                        np.testing.assert_allclose(v,float(ref[metric]),atol=1e-7)
                    if name!='Mean':
                        history=read(result/(name+'_history.csv'))
                        assert [int(h['epoch']) for h in history]==list(range(1,7))
                        np.testing.assert_allclose(row['CCC'],float(history[-1][level+'_'+k]),atol=1e-7)
                rows.append(dict(level=level,model=name,OMG=axis,course_column=k,**row))
    if repeat:
        actual=read(repeat/'frame_predictions.csv')
        assert [r['key'] for r in frames]==[r['key'] for r in actual]
        for k in list(frames[0])[1:]:
            np.testing.assert_allclose(column(frames,k),column(actual,k),atol=2e-5,rtol=1e-4)
        print('New predictions agree on all frames')
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repeat',type=Path)
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    folder=Path('results')
    rows=check(folder,args.repeat)
    path=folder/'metrics_OMG.csv'
    if args.save:
        with path.open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        ref=read(path)
        assert len(ref)==len(rows)
        for r,s in zip(rows,ref):
            for k,v in r.items():
                if isinstance(v,str):
                    assert v==s[k]
                else:
                    np.testing.assert_allclose(v,float(s[k]),atol=1e-7)
    print('All checks passed: 42,956 frames, 226 clips, 24 metric rows.')

