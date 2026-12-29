"""Лабораторная работа № 3. Код запускается из любого каталога в Windows."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from types import SimpleNamespace
import os
import sys
import csv
import json
import argparse
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from voice_feature_extraction import OpenSMILE, core_dir, CONFIGS, DIMS, process_one

DEFAULT = Path(r"D:\NeuralNetworksData\NeuralNetworksData\data.part1")
SPLITS = {"R_train":("Ryerson","Video","train"),
          "R_test":("Ryerson","Video","test"),
          "O_train":("OMGEmotionChallenge/omg_TrainVideos","frames","train"),
          "O_valid":("OMGEmotionChallenge/omg_ValidVideos","frames","valid")}
SEED = 42


def write(path, fields, rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def get_data(dataset_root, file_list, max_num_clips=0):
    from pytorch.common.datasets_parsers.av_parser import AVDBParser
    # Аудио и метки общие для всех кадров клипа. Проверяем это до разбора.
    refs = {}
    with file_list.open(encoding='utf8') as fh:
        for line in fh:
            path, v, a, label, _ = line.split(" ",4)
            key = str(Path(path).parent)
            target = (int(label),float(v),float(a))
            if refs.setdefault(key,target)!=target:
                raise ValueError("Nonconstant labels " + key)
    parser = AVDBParser(str(dataset_root), str(file_list), max_num_clips=max_num_clips,
                        max_num_samples=1, load_image=False)
    data = parser.get_data()
    corrections=0
    for clip in data:
        rel = Path(clip.folder_rel_path).relative_to(dataset_root)
        if dataset_root.name == "Video":
            assert rel.name.startswith('01-') and int(rel.name.split('-')[2]) == clip.labels
            wave = dataset_root.parent/"Audio"/rel.parent/("03"+rel.stem[2:]+".wav")
        else:
            wave = dataset_root.parent/"wave"/(str(rel)+".wav")
        # При закрытии предыдущей группы парсер может передать путь следующей.
        # Берём файл именно текущего клипа и сверяем с его первой записью.
        if not wave.is_file() or wave != Path(clip.data_samples[0].wav_rel_path):
            raise ValueError("Inconsistent audio path: "+str(wave))
        corrections += int(Path(clip.wav_rel_path)!=wave)
        clip.wav_rel_path=str(wave)
        clip.audio_id=wave.relative_to(dataset_root.parent).as_posix()
        clip.source=rel.parts[0]
        assert refs[str(rel)]==(clip.labels,clip.valence,clip.arousal)
    assert len(set(c.audio_id for c in data))==len(data)
    if not max_num_clips:
        assert len(data)==sum(not(dataset_root.name=='Video' and t[0]==1)
                              for t in refs.values())
    print("clips:",len(data),"paths corrected:",corrections,flush=True)
    return data


def calc_features(data, opensmile_root_dir, opensmile_config_path, workers=6):
    """Один проход по WAV для всех выбранных конфигураций, без пропуска ошибок."""
    tasks=[(c.wav_rel_path,opensmile_root_dir,opensmile_config_path) for c in data]
    feat={k:[] for k in opensmile_config_path}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(meta,vec) in enumerate(pool.map(process_one,tasks,chunksize=4)):
            data[i].meta=meta
            data[i].nframes=len(vec['lld'])
            for k in feat:
                feat[k].append(vec[k])
            if (i+1)%100==0:
                print(i+1,"/",len(data),flush=True)
    matrices={k:np.concatenate(v) if k=='lld' else np.stack(v) for k,v in feat.items()}
    return matrices, np.asarray([c.labels for c in data],dtype=np.int32)


def extract(base,cache,workers):
    if os.name!='nt':
        raise RuntimeError("Use Windows for the supplied AVDBParser and paths")
    os.environ['TQDM_DISABLE']='1'
    cache.mkdir(exist_ok=True,parents=True)
    root=core_dir()
    configs={k:root/'config'/v for k,v in CONFIGS.items()}
    configs['lld']=configs['eGeMAPS']
    for name in ['R_train','R_test','O_valid','O_train']:
        sub,folder,split=SPLITS[name]
        directory=base/sub
        path=directory/(split+'_data_with_landmarks.txt')
        signed=hashlib.sha256(path.read_bytes()).hexdigest()
        dst=cache/name
        dst.mkdir(exist_ok=True)
        index=dst/'index.json'
        if index.exists():
            if json.loads(index.read_text(encoding='utf8'))['sha256']!=signed:
                raise RuntimeError("Please choose a fresh --cache")
            continue
        print(name,flush=True)
        data=get_data(directory/folder,path)
        x,labels=calc_features(data,root,configs,workers)
        for k,mat in x.items():
            np.save(dst/(k+'.npy'),mat)
        info=[[c.audio_id,c.source,int(y),float(c.valence),float(c.arousal),c.nframes,*c.meta]
              for c,y in zip(data,labels)]
        index.write_text(json.dumps(dict(sha256=signed,rows=info)),encoding='utf8')
        print(name,{k:m.shape for k,m in x.items()},flush=True)
        del x,mat,data
    names={k:OpenSMILE(root,v).process(b'', 'lld' if k=='lld' else 'func',names=True)
           for k,v in configs.items()}
    (cache/'columns.json').write_text(json.dumps(names,indent=2),encoding='utf8')

def libs():
    # Не загружаем torch в процессы извлечения признаков.
    global Accuracy, AccuracyRegression, FrameAccuracy, plt, joblib, SVC, LogisticRegression
    global Pipeline, PCA, StandardScaler, metrics, LinearDiscriminantAnalysis, RidgeCV
    global ExtraTreesRegressor, StratifiedGroupKFold, shuffle, threadpool_limits
    from accuracy import Accuracy, AccuracyRegression
    from video_feature_classification.accuracy import Accuracy as FrameAccuracy
    import matplotlib.pyplot as plt
    import joblib
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils import shuffle
    from sklearn import metrics
    from threadpoolctl import threadpool_limits


def pipeline(algorithm, pca_dim):
    stages=[("scale",StandardScaler())]
    if pca_dim>0:
        stages.append(("pca",PCA(n_components=pca_dim,svd_solver="full")))
    if algorithm=="LR":
        clf=LogisticRegression(C=.1,max_iter=3000,class_weight='balanced',random_state=SEED)
    elif algorithm=="SVM":
        clf=SVC(kernel='rbf',C=5,gamma='scale',class_weight='balanced',cache_size=256)
    else:
        raise ValueError(algorithm)
    return Pipeline(stages+[('classifier',clf)])


def classification(X_train,X_test,y_train,y_test,accuracy_fn,pca_dim:int=0,algorithm="SVM"):
    xt,yt=shuffle(X_train,y_train,random_state=SEED)
    clf=pipeline(algorithm,pca_dim).fit(xt,yt)
    y_pred=clf.predict(X_test)
    np.testing.assert_array_equal(y_test,accuracy_fn.target_clips)
    accuracy_fn.by_clips(y_pred)
    plt.close("all")
    return y_pred,clf


def measures(actual,pred):
    return [metrics.accuracy_score(actual,pred),metrics.f1_score(actual,pred,average="macro"),
            metrics.f1_score(actual,pred,average="weighted")]


def save_scores(folder,key,actual,pred):
    rep=metrics.classification_report(actual,pred,zero_division=0,output_dict=True)
    (folder/(key+".json")).write_text(json.dumps(rep,indent=2),encoding='utf8')
    np.savetxt(folder/(key+".csv"),metrics.confusion_matrix(actual,pred),fmt='%d',delimiter=',')


def load_split(cache,split):
    rows=json.loads((cache/split/"index.json").read_text(encoding='utf8'))['rows']
    data=[SimpleNamespace(audio_id=r[0],source=r[1],labels=r[2],valence=r[3],arousal=r[4],
                          nframes=r[5],rate=r[6],channels=r[7],samples=r[8],digest=r[9]) for r in rows]
    x={k:np.load(cache/split/(k+".npy"),mmap_mode='r') for k in DIMS}
    assert all(x[k].shape==(len(data),DIMS[k]) for k in CONFIGS)
    assert x['lld'].shape==(sum(c.nframes for c in data),DIMS['lld'])
    return data,x,np.array([c.labels for c in data],dtype=np.int32)


def frame_experiment(folder,tr,te,data_train,data_test,yt,yv):
    # Реальные дескрипторы LLD. Нет ручных меток эмоции для отдельных окон.
    ntr=np.array([c.nframes for c in data_train])
    nte=np.array([c.nframes for c in data_test])
    y=np.repeat(yt,ntr)
    truth=np.repeat(yv,nte)
    # Единый вес на класс. Обучение на всех акустических кадрах.
    lda=LinearDiscriminantAnalysis(solver="lsqr",shrinkage=.05,
                                   priors=np.ones(7)/7)
    clf=Pipeline([("scale",StandardScaler()),("lda",lda)])
    clf.fit(tr['lld'],y)
    pred=clf.predict(te['lld'])
    groups=[SimpleNamespace(labels=c.labels,data_samples=[c]*c.nframes) for c in data_test]
    evaluator=FrameAccuracy(groups,experiment_name=str(folder/"LLD_frames"))
    np.testing.assert_array_equal(evaluator.target_all,truth)
    with (folder/"LLD_frames.txt").open('w',encoding='utf8') as f,redirect_stdout(f):
        evaluator.by_frames(pred)
        plt.close("all")
    save_scores(folder,"LLD_frames",truth,pred)
    joblib.dump(clf,folder/"LLD.joblib",compress=3)
    np.savez_compressed(folder/"frame_predictions.npz",lengths=nte,actual=truth,pred=pred)
    write(folder/"frame_scores.csv",["n_train","n_eval","accuracy","macro_f1","weighted_f1"],
          [[len(y),len(truth),*measures(truth,pred)]])


def regression(folder,tr,te,train,test):
    y=np.array([[c.valence,c.arousal] for c in train])
    z=np.array([[c.valence,c.arousal] for c in test])
    ev=AccuracyRegression(test,threshold=.1)
    rows=[]
    outputs={'mean':np.tile(y.mean(0),(len(test),1))}
    for key in ['eGeMAPS','emobase']:
        for algo,model in [('ridge',Pipeline([('scale',StandardScaler()),
                      ('reg',RidgeCV(alphas=[1.,10.,100.,1000.,10000.]))])),
                  ('trees',ExtraTreesRegressor(n_estimators=160,min_samples_leaf=4,max_depth=14,
                     max_features=.35,random_state=SEED,n_jobs=3))]:
            model.fit(tr[key],y)
            tag=key+'_'+algo
            outputs[tag]=model.predict(te[key])
            joblib.dump(model,folder/(tag+'.joblib'),compress=3)
    with (folder/'regression.txt').open("w",encoding='utf8') as f,redirect_stdout(f):
        for tag,pred in outputs.items():
            print(tag)
            hit=ev.by_clips(z,pred)
            for j,k in enumerate(ev.target_names):
                e=pred[:,j]-z[:,j]
                rows.append([tag,k,hit[j],abs(e).mean(),np.sqrt((e**2).mean())])
    write(folder/'regression_scores.csv',['model','target','hit_percent','MAE','RMSE'],rows)
    write(folder/'regression.csv',['audio','true_v','true_a']+
          [k+'_'+s for k in outputs for s in ('v','a')],
          ([c.audio_id,*vals] for c,vals in zip(test,np.column_stack([z,*outputs.values()]))))


def cv_groups(train):
    # Объединяем источники с идентичным PCM, не удаляя записей из списков курса.
    parent={c.source:c.source for c in train}
    def find(s):
        while parent[s]!=s:
            s=parent[s]
        return s
    seen={}
    for c in train:
        u,v=find(c.source),find(seen.setdefault(c.digest,c.source))
        parent[max(u,v)]=min(u,v)
    return [find(c.source) for c in train]


def experiment(cache,out,name):
    folder=out/name
    folder.mkdir(exist_ok=True,parents=True)
    train_name,test_name=('R_train','R_test') if name=='RAVDESS' else ('O_train','O_valid')
    train,tr,y=load_split(cache,train_name)
    test,te,z=load_split(cache,test_name)
    assert not set(c.source for c in train)&set(c.source for c in test)
    assert not set(c.digest for c in train)&set(c.digest for c in test)
    assert set(y)==set(z) and len(set(y))==7
    folds=list(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=SEED).split(
        tr["GeMAPS"],y,groups=cv_groups(train)))
    split_ids=np.full(len(y),-1)
    for j,(idx,val) in enumerate(folds):
        assert len(set(y[idx]))==7
        split_ids[val]=j
    assert min(split_ids)==0
    for part,group,mat in [(train_name,train,tr),(test_name,test,te)]:
        write(folder/(part+'.csv'),["path","source","label","valence","arousal","frames",
              "rate","channels","samples","sha256_16k","fold"],
              ([c.audio_id,c.source,c.labels,c.valence,c.arousal,c.nframes,c.rate,
                 c.channels,c.samples,c.digest,split_ids[i] if part==train_name else '']
               for i,c in enumerate(group)))
        np.savez_compressed(folder/(part+'.npz'),**{k:mat[k] for k in CONFIGS})
    # Выбор варианта только по среднему Macro-F1 четырёх обучающих разбиений.
    specs=[(k,algo,dim) for k in CONFIGS for algo,dim in [('LR',0),('SVM',0),('SVM',40)]]
    cv=[]
    for k,algo,dim in specs:
        key=k+'_'+algo+('_PCA' if dim else '')
        scores=[]
        for idx,val in folds:
            x0,y0=shuffle(tr[k][idx],y[idx],random_state=SEED)
            clf=pipeline(algo,dim).fit(x0,y0)
            pred=clf.predict(tr[k][val])
            scores.append(metrics.f1_score(y[val],pred,labels=np.unique(y),average="macro",zero_division=0))
        cv.append([key,*scores,np.mean(scores)])
        print(name,key,'CV',cv[-1][-1],flush=True)
    selected=max(cv,key=lambda r:r[-1])[0]
    write(folder/'cv.csv',['model','fold0','fold1','fold2','fold3','mean_macro_f1'],cv)
    guesses={}
    rows=[]
    for (k,algo,dim),record in zip(specs,cv):
        key=record[0]
        ev=Accuracy(test,experiment_name=str(folder/key))
        with (folder/(key+'.txt')).open('w',encoding='utf8') as f,redirect_stdout(f):
            pred,model=classification(tr[k],te[k],y,z,ev,dim,algo)
            print(model)
            if dim:
                print("PCA explained variance", model['pca'].explained_variance_ratio_.sum())
        if key==selected:
            joblib.dump(model,folder/'selected.joblib',compress=3)
        save_scores(folder,key,z,pred)
        guesses[key]=pred
        rows.append([key,int(key==selected),*measures(z,pred)])
        print(name,rows[-1],flush=True)
    write(folder/'scores.csv',['model','selected','accuracy','macro_f1','weighted_f1'],rows)
    write(folder/'predictions.csv',['path','actual',*guesses],
          zip([c.audio_id for c in test],z,*guesses.values()))
    frame_experiment(folder,tr,te,train,test,y,z)
    if name=='OMG':
        regression(folder,tr,te,train,test)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=DEFAULT)
    parser.add_argument('--cache',type=Path,default=ROOT/'cache')
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--stage',choices=['all','extract','train'],default='all')
    parser.add_argument('--dataset',choices=['RAVDESS','OMG','both'],default='both')
    args=parser.parse_args()
    if args.stage!='train':
        extract(args.data.resolve(),args.cache,args.workers)
    if args.stage=='extract':
        return
    libs()
    with threadpool_limits(limits=2):
        for name in ['RAVDESS','OMG']:
            if args.dataset in ('both',name):
                experiment(args.cache,args.out,name)
    if (args.cache/'columns.json').is_file():
        (args.out/'columns.json').write_bytes((args.cache/'columns.json').read_bytes())


if __name__=='__main__':
    main()
