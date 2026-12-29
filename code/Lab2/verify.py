"""Независимая проверка сохранённых прогнозов без повторного обучения."""
import argparse
import csv
from pathlib import Path
from collections import Counter
import json
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def summary(folder, data=None, cache=None):
    rv = folder.name.startswith('R')
    cap = 50 if folder.name.endswith('_50') else 0
    models = 'ABCDEFG' if cap else 'CG'
    labels = np.arange(2,9) if rv else np.arange(7)
    names = ('R_train','R_test') if rv else ('O_train','O_valid')
    scores = read(folder/'scores.csv')
    assert len(scores) == len(models)*2
    frames, clips = [read(folder/(lv+'.csv')) for lv in ('frames','clips')]
    assert len(set(t['id'] for t in frames)) == len(frames)
    grouped = {}
    for t in frames:
        grouped.setdefault(t['id'].rsplit('/',1)[0], []).append(t)
    assert list(grouped) == [r['id'] for r in clips]
    for row in clips:
        block = grouped[row['id']]
        assert all(t['true']==row['true'] for t in block)
        for m in models:
            preds = sorted(int(t[m]) for t in block)
            mid = len(preds)//2
            assert (preds[mid]+preds[(len(preds)-1)//2])//2 == int(row[m])
    for level,rows in [('frames',frames),('clips',clips)]:
        t = [int(r['true']) for r in rows]
        assert set(t)==set(labels)
        for m in models:
            pred = [int(r[m]) for r in rows]
            s, = [r for r in scores if r['model']==m and r['level']==level]
            assert len(pred)==int(s['n'])
            cm=confusion_matrix(t,pred,labels=labels)
            assert cm.sum()==len(rows)
            np.testing.assert_array_equal(cm, np.loadtxt(folder/(m+'_'+level+'.csv'),delimiter=','))
            np.testing.assert_allclose(np.trace(cm)/len(rows), float(s['accuracy']))
            saved = json.loads((folder/(m+'_'+level+'.json')).read_text())
            for j,k in enumerate(labels):
                v=2*cm[j,j]/(cm[j].sum()+cm[:,j].sum())
                np.testing.assert_allclose(saved[str(k)]['f1-score'],v)
            for avg in ['macro','weighted']:
                np.testing.assert_allclose(f1_score(t,pred,average=avg),float(s[avg+'_f1']))
    if not rv:
        rr=read(folder/'regression.csv')
        assert [r['id'] for r in rr]==list(grouped)
        for s in read(folder/'regression_scores.csv'):
            field=s['field'][0].lower()
            method={'ridge':'pred','trees':'trees','train_mean':'mean'}[s['model']]
            actual=np.array([float(r['true_'+field]) for r in rr])
            pred=np.array([float(r[method+'_'+field]) for r in rr])
            err=pred-actual
            valid=np.abs(pred.astype('f')-actual.astype('f'))<np.float32(.1)
            np.testing.assert_allclose([valid.mean()*100,np.abs(err).mean(),np.mean(err**2)**.5],
                [float(s[k]) for k in ['hit_percent','mae','rmse']])
    if data:
        # Независимое чтение исходных списков без AVDBParser.
        paths=([data/'Ryerson'/(s+'_data_with_landmarks.txt') for s in ('train','test')] if rv
               else [data/'OMGEmotionChallenge'/('omg_'+s.title()+'Videos')/(s+'_data_with_landmarks.txt')
                     for s in ('train','valid')])
        groups=set()
        for n,path in enumerate(paths):
            seen=Counter()
            cc,fc=Counter(),Counter()
            sources=set()
            pos=0
            with path.open(encoding='utf8') as fh:
                for line in fh:
                    img,v,a,y,_=line.split(' ',4)
                    if rv and y=='1':
                        continue
                    img=img.replace('\\','/')
                    clip=img.rsplit('/',1)[0]
                    sources.add(clip.split('/')[0])
                    if cap and seen[clip]>=cap:
                        continue
                    if seen[clip]==0:
                        cc[y]+=1
                    seen[clip]+=1
                    fc[y]+=1
                    if n:
                        assert frames[pos]['id']==img and frames[pos]['true']==y
                        if not rv and seen[clip]==1:
                            regrow=rr[len(seen)-1]
                            np.testing.assert_allclose([float(regrow['true_v']),float(regrow['true_a'])],
                                                       [float(v),float(a)],atol=1e-7)
                        pos+=1
            if n:
                assert pos==len(frames)
            assert not groups & sources
            groups.update(sources)
            for r in read(folder/'counts.csv'):
                if r['split']==names[n]:
                    assert cc[r['label']]==int(r['clips']) and fc[r['label']]==int(r['frames'])
    if cache:
        # Загружайте joblib только из собственного доверенного запуска.
        import joblib
        from video_feature_classification.main import read_split, with_changes, by_group
        arr, _, vc, _=read_split(cache,names[1],cap,data)
        for m in models:
            z = (arr[:,:68] if m=='A' else arr[:,68:94] if m=='B' else
                 with_changes(arr,vc) if m=='F' else arr[:,68:])
            clf=joblib.load(folder/(m+'.joblib'))
            if m not in ('D','G'):
                assert max(clf[-1].n_iter_)<clf[-1].max_iter
            yp=clf.predict(z)
            np.testing.assert_array_equal(yp,[int(r[m]) for r in frames])
        if not rv:
            u=by_group(arr[:,68:],[len(c.data_samples) for c in vc],np.mean)
            for job,prefix in [('regression','pred'),('trees','trees')]:
                yp=joblib.load(folder/(job+'.joblib')).predict(u)
                np.testing.assert_allclose(yp,[[float(r[prefix+'_v']),float(r[prefix+'_a'])] for r in rr],atol=1e-6)
    print('OK',folder.name,len(frames),'frames',len(clips),'clips',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--cache',type=Path)
    args=ap.parse_args()
    if args.cache and not args.data:
        ap.error('--cache requires --data')
    for name in ['RAVDESS_50','OMG_50','OMG_all']:
        summary(args.out/name,args.data,args.cache)
    print('All checks passed.')

