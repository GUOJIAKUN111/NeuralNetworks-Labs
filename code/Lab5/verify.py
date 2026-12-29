"""Recompute metrics without PyTorch and check every sampled window (course data not needed)."""
from pathlib import Path
import numpy as np
import csv, argparse, json


def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))


def save(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def metrics(y,z):
    y,z=y.astype(float),z.astype(float)
    m=np.cov(y,z,bias=True)
    value=2*m[0,1]/(m.trace()+(y.mean()-z.mean())**2)
    return dict(CCC=value,MAE=np.abs(y-z).mean(),RMSE=np.mean((y-z)**2)**.5,
                hits=int((np.abs(y.astype('f')-z.astype('f'))<.1).sum()))


def clip_info(folder,s):
    d=read(folder/(s+'_clips.csv'))
    n=np.array([int(r['n']) for r in d])
    y=np.array([[float(r['V']),float(r['A'])] for r in d],dtype='f')
    num=np.load(folder/(s+'_numbers.npy'))
    assert len(num)==sum(n)
    assert min(np.diff(num)[np.diff(np.repeat(np.arange(len(n)),n))==0])>0
    return n,y,[r['clip'] for r in d]


def check_ix(ids,n,step,valid=False):
    # ids arranged by clip, then window and frame.
    delta=np.minimum(step,(n-1)//7)
    left=np.cumsum(n)-n
    assert ids.shape[0]==len(n) and ids.shape[-1]==8
    assert np.all(ids[:,:,0]>=left[:,None]) and np.all(ids[:,:,-1]<(left+n)[:,None])
    assert np.all(np.diff(ids,axis=-1)==delta[:,None,None])
    if valid:
        for i in range(5):
            np.testing.assert_array_equal(ids[:,i,0],left+np.round((n-1-7*delta)*i/4))
    return delta


def audit(folder,epochs,replay):
    tn,ty,tk=clip_info(folder,'train')
    n,y,keys=clip_info(folder,'valid')
    assert len(tn)==1954 and sum(tn)==355135 and len(n)==226 and sum(n)==42956
    sources=read(Path('results/source_check.csv'))
    assert [r['clip'] for r in sources]==tk+keys and max(float(r['max_error']) for r in sources)<1e-6
    tr={r['source'] for r in sources if r['split']=='train'}
    unseen=np.array([r['source'] not in tr for r in sources if r['split']=='valid'])
    assert unseen.sum()==101
    subsets={'all':n>0,'long':n>=57,'new_source':unseen,'shared_source':~unseen}
    pred=read(folder/'predictions.csv')
    scores=read(folder/'metrics.csv')
    hist=read(folder/'history.csv')
    assert len(pred)==12*226 and len(hist)==epochs*12 and len(scores)==24
    output=[]
    for step in [1,2,4,8]:
        for seed in [1234,2025,3407]:
            name=f's{step}_r{seed}'
            a=np.load(folder/(name+'_train.npz'))['indices']
            assert a.shape==(epochs,len(tn),8)
            check_ix(a.transpose(1,0,2),tn,step)
            b=np.load(folder/(name+'_valid.npz'))
            raw=b['raw']
            assert raw.shape==(226,5,2)
            if replay:
                copy=np.load(replay/(name+'_valid.npz'))
                np.testing.assert_array_equal(b['indices'],copy['indices'])
                np.testing.assert_allclose(raw,copy['raw'],atol=2e-5,rtol=1e-4)
            used=check_ix(b['indices'],n,step,True)
            z=raw.mean(axis=1)
            table=[r for r in pred if int(r['step'])==step and int(r['seed'])==seed]
            assert [r['clip'] for r in table]==keys
            np.testing.assert_array_equal(used,[int(r['actual_step']) for r in table])
            h=[r for r in hist if r['model']==name]
            assert [int(r['epoch']) for r in h]==list(range(1,epochs+1))
            for k,axis in enumerate(['arousal','valence']):
                for field,data in [(axis,y),('pred_'+axis,z)]:
                    np.testing.assert_array_equal(data[:,k],np.array([float(r[field]) for r in table],dtype='f'))
                ref=next(r for r in scores if r['model']==name and r['axis']==axis)
                for sub,keep in subsets.items():
                    m=metrics(y[keep,k],z[keep,k])
                    m['percent']=100*m['hits']/int(keep.sum())
                    if sub=='all':
                        for metric,v in m.items():
                            np.testing.assert_allclose(v,float(ref[metric]),atol=1e-7)
                        np.testing.assert_allclose(m['CCC'],float(h[-1][axis+'_CCC']),atol=1e-7)
                    output.append(dict(epochs=epochs,step=step,seed=seed,subset=sub,n=int(keep.sum()),axis=axis,
                        unique_train_frames=len(np.unique(a)),unique_valid_frames=len(np.unique(b['indices'])),**m))
    print(folder, 'verified',epochs*1954*12,'training windows and',226*5*12,'validation windows (last epoch)')
    return output


def aggregate(rows):
    result=[]
    for epochs in [12,36]:
        for subset in ['all','long','new_source','shared_source']:
            for step in [1,2,4,8]:
                sel=[r for r in rows if r['epochs']==epochs and r['subset']==subset and r['step']==step]
                avg=dict(epochs=epochs,subset=subset,n=sel[0]['n'],step=step)
                for field in ('CCC','MAE','RMSE','percent'):
                    cols=[]
                    for axis in ('valence','arousal'):
                        v=np.array([r[field] for r in sel if r['axis']==axis])
                        avg[axis+'_'+field]=v.mean()
                        cols.append(v)
                    values=np.mean(cols,axis=0)
                    avg['mean_'+field]=values.mean()
                    avg['sd_'+field]=values.std(ddof=1)
                result.append(avg)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--replay',type=Path,help='Parent folder with results and extended replays')
    args=parser.parse_args()
    rows=[]
    for s,epochs in [('results',12),('extended',36)]:
        rows+=audit(Path(s),epochs,args.replay/s if args.replay else None)
    for filename,data in [('audit.csv',rows),('summary.csv',aggregate(rows))]:
        if args.save:
            save(Path(filename),data)
        else:
            ref=read(Path(filename))
            assert len(ref)==len(data)
            for r,s in zip(ref,data):
                for k,v in s.items():
                    if isinstance(v,str):assert v==r[k]
                    else:np.testing.assert_allclose(v,float(r[k]),atol=1e-7)
    print('Passed: 24 runs, 5424 clip predictions, all scores and subgroup comparisons.')

