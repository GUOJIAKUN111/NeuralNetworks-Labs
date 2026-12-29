"""Independent checks using NumPy and the standard library. Run in Lab6."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np

root=Path('results')
modes=('mean_var','mean','mean_std')
seeds=(1234,2025,3407)
axes=('arousal','valence')


def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))


def save(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def arr(rows,k):return np.array([float(r[k]) for r in rows])


def stats(y,z):
    y,z=y.astype(float),z.astype(float)
    c=np.cov(y,z,bias=True)
    diff=y-z
    hits=int((np.abs(y.astype('f')-z.astype('f'))<.1).sum())
    return dict(CCC=2*c[0,1]/(c.trace()+(y.mean()-z.mean())**2),MAE=np.abs(diff).mean(),
                RMSE=np.sqrt(np.mean(diff**2)),hits=hits,percent=100*hits/len(y))


def check_data(args):
    tr,va=[read(root/(s+'.csv')) for s in ('train','valid')]
    assert len(tr)==1954 and len(va)==226
    for k in ('clip','wav_sha256'):
        assert not {r[k] for r in tr}&{r[k] for r in va}
    for s,d in [('train',tr),('valid',va)]:
        assert len(set(r['clip'] for r in d))==len(d)
        for r in d:
            samples=int(r['samples']);sr=int(r['rate'])
            assert sr==16000 and int(r['T'])==1+((samples*22050+sr-1)//sr)//256
            if args.data:
                wav=args.data/'OMGEmotionChallenge'/('omg_'+s.title()+'Videos')/'wave'/(r['clip']+'.wav')
                assert hashlib.sha256(wav.read_bytes()).hexdigest()==r['wav_sha256']
        if args.cache:
            path=args.cache/(s+'.npy')
            x=np.load(path,mmap_mode='r')
            assert x.shape==(sum(int(r['T']) for r in d),80)
            assert np.isfinite(x).all() and x.min()>=-4 and x.max()<=4
            with path.open('rb') as f:
                h=hashlib.sha256()
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
            assert h.hexdigest()==json.loads((root/'run.json').read_text())[s+'_sha256']
            if s=='train':
                norm=np.load(root/'norm.npz')
                np.testing.assert_allclose(x.mean(0,dtype=float),norm['mean'],atol=1e-6)
                np.testing.assert_allclose(x.std(0,dtype=float).clip(.0001),norm['std'],atol=1e-6)
    sources=read(root/'source_check.csv')
    assert [r['clip'] for r in sources]==[r['clip'] for r in tr+va]
    assert max(arr(sources,'max_error'))<1e-6
    known={r['source'] for r in sources if r['split']=='train'}
    unseen=np.array([r['source'] not in known for r in sources if r['split']=='valid'])
    assert unseen.sum()==101
    return tr,va,unseen


def check(args):
    tr,va,unseen=check_data(args)
    table=read(root/'predictions.csv')
    scores=read(root/'metrics.csv')
    hist=read(root/'history.csv')
    assert len(table)==2034 and len(hist)==270 and len(scores)==18
    if args.replay:
        out=read(args.replay/'predictions.csv')
        assert len(out)==len(table)
        for r,b in zip(table,out):
            assert all(r[k]==b[k] for k in ('mode','seed','clip'))
        for k in axes:
            np.testing.assert_allclose(arr(table,'pred_'+k),arr(out,'pred_'+k),rtol=1e-4,atol=2e-5)
        print('All saved weights reproduced their predictions.')
    y=np.stack([arr(va,k) for k in axes],1).astype('f')
    groups={'all':np.ones(len(va),bool),'unseen':unseen,'shared':~unseen,
            'short':arr(va,'seconds')<5,'long':arr(va,'seconds')>=5}
    rows=[]
    for mode in (*modes,'constant'):
        for seed in (seeds if mode!='constant' else (0,)):
            if mode=='constant':
                z=np.tile([arr(tr,k).mean() for k in axes],(len(va),1)).astype('f')
            else:
                def choose(t):return [r for r in t if r['mode']==mode and int(r['seed'])==seed]
                pred=choose(table)
                assert [r['clip'] for r in pred]==[r['clip'] for r in va]
                for j,k in enumerate(axes):np.testing.assert_array_equal(arr(pred,k).astype('f'),y[:,j])
                z=np.stack([arr(pred,'pred_'+k) for k in axes],1).astype('f')
                h=choose(hist)
                assert [int(r['epoch']) for r in h]==list(range(1,31))
                assert np.isfinite(arr(h,'train_loss')).all() and np.isfinite(arr(h,'valid_loss')).all()
            for sub,mask in groups.items():
                for j,k in enumerate(axes):
                    m=stats(y[mask,j],z[mask,j])
                    if sub=='all' and mode!='constant':
                        ref=next(r for r in choose(scores) if r['axis']==k)
                        for key,value in m.items():np.testing.assert_allclose(float(ref[key]),value,atol=1e-7)
                        np.testing.assert_allclose(float(h[-1][k+'_CCC']),m['CCC'],atol=1e-7)
                    rows.append(dict(mode=mode,seed=seed,subset=sub,n=int(mask.sum()),axis=k,**m))
    summary=[]
    for sub in groups:
        for mode in (*modes,'constant'):
            sel=[r for r in rows if r['mode']==mode and r['subset']==sub]
            entry=dict(mode=mode,subset=sub,n=sel[0]['n'])
            for field in ('CCC','MAE','RMSE','percent'):
                x=arr(sel,field).reshape(-1,2)
                for j,k in enumerate(axes):entry[k+'_'+field]=x[:,j].mean()
                entry['mean_'+field]=x.mean()
                if field=='CCC':entry['SD']=x.mean(1).std(ddof=1) if len(x)>1 else 0.
            summary.append(entry)
    for path,data in [(root/'subgroups.csv',rows),(root/'summary.csv',summary)]:
        if args.save:save(path,data)
        else:
            loaded=read(path)
            assert len(loaded)==len(data)
            for r,q in zip(loaded,data):
                for k,v in q.items():
                    if isinstance(v,str):assert r[k]==v
                    else:np.testing.assert_allclose(float(r[k]),v,atol=1e-7)
    print('OK: 2180 labels and lengths, 270 epochs, 2034 predictions, 18 metric rows, 5 evaluation sets.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    p.add_argument('--cache',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--replay',type=Path)
    check(p.parse_args())

