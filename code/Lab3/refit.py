"""Повтор обучения по числовым таблицам без WAV и без чтения joblib."""
from pathlib import Path
import csv
import sys
import argparse
import numpy as np
from sklearn.metrics import f1_score
from sklearn.utils import shuffle
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'audio_feature_classification'))
import main as lab

def read(f):
    with f.open(encoding='utf8') as inp:
        return list(csv.DictReader(inp))

def rerun(folder, train, test):
    train_meta=read(folder/(train+'.csv'))
    y=np.array([int(t['label']) for t in train_meta],np.int32)
    folds=np.array([int(t['fold']) for t in train_meta])
    truth=read(folder/'predictions.csv')
    with np.load(folder/(train+'.npz')) as x,np.load(folder/(test+'.npz')) as v:
        for row in read(folder/'cv.csv'):
            name=row['model']
            key,algo,*flag=name.split('_')
            def fit(indices):
                a,b=shuffle(x[key][indices],y[indices],random_state=lab.SEED)
                return lab.pipeline(algo,40 if flag else 0).fit(a,b)
            for i in range(4):
                valid=folds==i
                pred=fit(~valid).predict(x[key][valid])
                score=f1_score(y[valid],pred,average='macro',labels=np.unique(y),zero_division=0)
                np.testing.assert_allclose(score,float(row['fold'+str(i)]),atol=1e-7)
            yp=fit(np.arange(len(y))).predict(v[key])
            np.testing.assert_array_equal(yp,[int(t[name]) for t in truth])
            print(folder.name,name,'OK',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=root/'results')
    opt=parser.parse_args()
    lab.libs()
    with threadpool_limits(limits=2):
        rerun(opt.out/'RAVDESS','R_train','R_test')
        rerun(opt.out/'OMG','O_train','O_valid')
    print('Reproduced 18 classifiers and 72 fold scores.')
