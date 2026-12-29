"""Проверка без переобучения. Базовый режим требует только NumPy."""
import argparse
import csv
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
SIZES={'R_train':1120,'R_test':224,'O_train':1954,'O_valid':226}


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def check_source(base,part,rows):
    from audio_feature_classification.voice_feature_extraction import read_pcm
    split=part.split('_')[1]
    rav=part.startswith('R')
    directory=base/('Ryerson' if rav else 'OMGEmotionChallenge/omg_'+split.title()+'Videos')
    paths={}
    with (directory/(split+'_data_with_landmarks.txt')).open(encoding='utf8') as f:
        for line in f:
            img,v,a,label,_=line.split(' ',4)
            if rav and label=='1':
                continue
            source,clip,_=img.replace('\\','/').split('/')
            if rav:
                key='Audio/'+source+'/'+clip.replace('01-','03-',1).replace('.mp4','.wav')
            else:
                key='wave/'+source+'/'+clip+'.wav'
            info=(source,label,float(v),float(a))
            assert paths.setdefault(key,info)==info
    assert list(paths)==[r['path'] for r in rows]
    for r in rows:
        s,y,v,a=paths[r['path']]
        assert (s,y,v,a)==(r['source'],r['label'],float(r['valence']),float(r['arousal']))
        _,meta=read_pcm(directory/r['path'])
        assert meta==(int(r['rate']),int(r['channels']),int(r['samples']),r['sha256_16k'])
    print("WAV OK",part,len(rows),flush=True)


def check_table(folder,stem,actual,pred,metrics,labels):
    cm=np.zeros((7,7),int)
    assert set(np.unique(actual))==set(labels)
    assert set(np.unique(pred))<=set(labels)
    np.add.at(cm,(actual-labels[0],pred-labels[0]),1)
    np.testing.assert_array_equal(cm,np.loadtxt(folder/(stem+'.csv'),delimiter=','))
    counts=cm.sum(1)
    f1=2*cm.diagonal()/(counts+cm.sum(0))
    report=json.loads((folder/(stem+'.json')).read_text())
    np.testing.assert_allclose(f1,[report[str(i)]['f1-score'] for i in labels])
    np.testing.assert_allclose([np.trace(cm)/cm.sum(),f1.mean(),np.average(f1,weights=counts)],
                               [float(metrics[s]) for s in ['accuracy','macro_f1','weighted_f1']])


def run(args,dataset,tr,te):
    folder=args.out/dataset
    train,test=[read(folder/(part+'.csv')) for part in [tr,te]]
    labs=[int(r['label']) for r in test]
    labels=sorted(set(labs))
    for part,group in [(tr,train),(te,test)]:
        assert len(set(r['path'] for r in group))==len(group)==SIZES[part]
        if args.data:
            check_source(args.data,part,group)
        with np.load(folder/(part+'.npz')) as mat:
            for k,n in [('GeMAPS',62),('eGeMAPS',88),('emobase',988)]:
                assert mat[k].shape==(len(group),n) and np.isfinite(mat[k]).all()
    for key in ['source','sha256_16k']:
        assert not {r[key] for r in train}&{r[key] for r in test}
    folds={}
    for row in train:
        assert folds.setdefault(row['source'],row['fold'])==row['fold']
    assert set(folds.values())==set('0123')
    by_digest={}
    for row in train:
        assert by_digest.setdefault(row['sha256_16k'],row['fold'])==row['fold']
    predictions=read(folder/'predictions.csv')
    assert [r['path'] for r in predictions]==[r['path'] for r in test]
    assert [int(r['actual']) for r in predictions]==labs
    scores=read(folder/'scores.csv')
    cv=read(folder/'cv.csv')
    assert len(scores)==len(cv)==9
    for row in cv:
        np.testing.assert_allclose(float(row['mean_macro_f1']),np.mean([float(row['fold'+str(i)]) for i in range(4)]))
    selected,=[r['model'] for r in scores if int(r['selected'])]
    assert selected==max(cv,key=lambda r:float(r['mean_macro_f1']))['model']
    for row in scores:
        name=row['model']
        guess=np.array([int(r[name]) for r in predictions])
        check_table(folder,name,np.array(labs),guess,row,labels)
    with np.load(folder/'frame_predictions.npz') as arr:
        lengths=np.array([int(r['frames']) for r in test])
        np.testing.assert_array_equal(lengths,arr['lengths'])
        np.testing.assert_array_equal(np.repeat(labs,lengths),arr['actual'])
        frame_row=read(folder/'frame_scores.csv')[0]
        assert int(frame_row['n_train'])==sum(int(r['frames']) for r in train)
        assert len(arr['actual'])==int(frame_row['n_eval'])
        check_table(folder,'LLD_frames',arr['actual'],arr['pred'],frame_row,labels)
    if dataset=='OMG':
        reg=read(folder/'regression.csv')
        assert [r['audio'] for r in reg]==[r['path'] for r in test]
        for r in read(folder/'regression_scores.csv'):
            key=r['target'][0].lower()
            t=np.array([float(d[r['target'].lower()]) for d in test])
            np.testing.assert_allclose(t,[float(d['true_'+key]) for d in reg])
            pred=np.array([float(d[r['model']+'_'+key]) for d in reg])
            err=pred-t
            hit=(np.abs(pred.astype('f')-t.astype('f'))<np.float32(.1)).mean()*100
            np.testing.assert_allclose([hit,abs(err).mean(),np.sqrt((err**2).mean())],
                                       [float(r[k]) for k in ['hit_percent','MAE','RMSE']])
    if args.models:
        import joblib
        with np.load(folder/(te+'.npz')) as mat:
            yp=joblib.load(folder/'selected.joblib').predict(mat[selected.split('_')[0]])
            np.testing.assert_array_equal(yp,[int(r[selected]) for r in predictions])
            if dataset=='OMG':
                for k in ['eGeMAPS','emobase']:
                    for a in ['trees','ridge']:
                        key=k+'_'+a
                        pred=joblib.load(folder/(key+'.joblib')).predict(mat[k])
                        np.testing.assert_allclose(pred,[[float(d[key+'_v']),float(d[key+'_a'])]
                                                   for d in reg],atol=1e-5)
        if args.cache:
            x=np.load(args.cache/te/'lld.npy')
            yp=joblib.load(folder/'LLD.joblib').predict(x)
            np.testing.assert_array_equal(yp,np.load(folder/'frame_predictions.npz')['pred'])
    print(dataset,selected,'OK',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Do not use Python -O")
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'results')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--models',action='store_true',help='Load ONLY locally trusted joblib files')
    args=ap.parse_args()
    run(args,'RAVDESS','R_train','R_test')
    run(args,'OMG','O_train','O_valid')
    print('All checks passed.')

