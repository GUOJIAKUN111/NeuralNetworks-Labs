"""Лабораторная работа № 2. Основные функции шаблона video_feature_classification."""
import argparse
import csv
import gc
import json
import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from itertools import groupby

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "video_feature_classification"))
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from accuracy import Accuracy, AccuracyRegression

DEFAULT = Path(r"D:\NeuralNetworksData\NeuralNetworksData\data.part1")
SPLITS = {
    "R_train": ("Ryerson", "Video", "train"),
    "R_test": ("Ryerson", "Video", "test"),
    "O_train": ("OMGEmotionChallenge/omg_TrainVideos", "frames", "train"),
    "O_valid": ("OMGEmotionChallenge/omg_ValidVideos", "frames", "valid"),
}
SEED = 42
cv2.setNumThreads(1)


def get_data(dataset_root, file_list, max_num_clips=0, max_num_samples=50):
    # Исходный парсер курса. Изображения читаются в calc_features по мере надобности.
    parser = AVDBParser(str(dataset_root), str(Path(file_list).resolve()),
                        max_num_clips=max_num_clips, max_num_samples=max_num_samples,
                        ungroup=False, load_image=False)
    return parser.get_data()


# Пары точек для 24 нормированных расстояний. Порядок фиксирован.
PAIRS = np.array([
    (48, 54), (51, 57), (62, 66), (61, 67), (63, 65), (33, 51),
    (30, 48), (30, 54), (30, 8), (51, 8), (48, 8), (54, 8),
    (36, 39), (37, 41), (38, 40), (42, 45), (43, 47), (44, 46),
    (17, 36), (19, 37), (21, 39), (22, 42), (24, 44), (26, 45)])


def clip_features(clip):
    samples = clip.data_samples
    p = np.asarray([s.landmarks for s in samples], dtype=np.float32)
    left, right = p[:, 36:42].mean(1), p[:, 42:48].mean(1)
    delta = right - left
    scale = np.linalg.norm(delta, axis=1)
    if not np.isfinite(p).all() or np.any(scale < 1e-5):
        raise ValueError("Invalid eye centres in " + clip.folder_rel_path)
    # Матрица подобия переводит центры глаз в (14,16) и (34,16).
    a, b = (delta * (20 / scale**2)[:, None]).T
    x, y = left.T
    mat = np.stack([a, b, 14-a*x-b*y, -b, a, 16+b*x-a*y], 1).reshape(-1, 2, 3)
    base = np.linalg.norm(p - p[:, 30:31], axis=2)
    geo = np.linalg.norm(p[:, PAIRS[:, 0]] - p[:, PAIRS[:, 1]], axis=2) / scale[:, None]
    # Знаковая высота уголков рта относительно середины губ, в системе глаз.
    rel = p[:, [48, 54]] - p[:, [51, 57]].mean(1, keepdims=True)
    corners = (rel * mat[:, None, 1, :2]).sum(2) / 20
    geo = np.column_stack([geo, corners])
    hog = cv2.HOGDescriptor((48, 48), (16, 16), (16, 16), (8, 8), 9)
    texture = np.empty((len(samples), 324), dtype=np.float32)
    for k, sample in enumerate(samples):
        img = sample.image
        if img is None:
            img = cv2.imread(sample.img_rel_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError("Cannot decode " + sample.img_rel_path)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        patch = cv2.warpAffine(img, mat[k], (48, 48), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        texture[k] = hog.compute(patch).ravel()
    return np.column_stack([base, geo, texture]), [s.labels for s in samples]


def calc_features(data):
    # Одна строка на каждый кадр. map сохраняет порядок клипов в списке.
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(clip_features, data))
    feat, targets = zip(*rows)
    feat = np.vstack(feat).astype(np.float32, copy=False)
    if not np.isfinite(feat).all():
        raise ValueError("Non-finite features")
    return feat, np.concatenate(targets).astype(np.int32)


def sources(base, name):
    sub, folder, split = SPLITS[name]
    return base / sub / folder, base / sub / (split + "_data_with_landmarks.txt")


def chunks(path):
    # Ни один клип не разбивается между частями. Это ограничивает расход ОЗУ.
    lines = []
    with path.open(encoding="utf-8") as stream:
        for _, group in groupby(stream, lambda s: os.path.dirname(s.split(' ', 1)[0])):
            lines.extend(group)
            if len(lines) >= 7000:
                yield lines
                lines = []
        if lines:
            yield lines


def extract(base, name, cache):
    frames, file_list = sources(base, name)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    if (target / 'index.json').exists():
        return
    target.mkdir(exist_ok=True)
    os.environ["TQDM_DISABLE"] = "1"
    index, seen = [], set()
    n = 0
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        temp_list = Path(tmp) / 'chunk.txt'
        for k, lines in enumerate(chunks(file_list)):
            temp_list.write_text(''.join(lines), encoding='utf-8')
            clips = get_data(frames, temp_list, max_num_samples=0)
            feat, labels = calc_features(clips)
            assert len(feat) == len(labels)
            np.save(target / f'{k}.npy', feat)
            for c in clips:
                clip_id = Path(c.folder_rel_path).relative_to(frames).as_posix()
                if clip_id in seen:
                    raise ValueError("Non-contiguous clip " + clip_id)
                seen.add(clip_id)
                if not all(s.labels == c.labels for s in c.data_samples):
                    raise ValueError("Inconsistent labels " + clip_id)
                index.append([clip_id, c.labels, float(c.valence), float(c.arousal),
                              [Path(s.img_rel_path).name for s in c.data_samples]])
            n += len(feat)
            print(name, "frames", n, "clips", len(index), flush=True)
            del clips, feat
    (target / 'index.json').write_text(json.dumps(dict(parts=k+1, clips=index,
        source=str(file_list.resolve()), size=file_list.stat().st_size,
        mtime=file_list.stat().st_mtime_ns)), encoding='utf-8')


import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier, RidgeCV
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from threadpoolctl import threadpool_limits


def write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def read_split(cache, name, limit, base):
    folder = cache / name
    idx = json.loads((folder / 'index.json').read_text(encoding='utf-8'))
    src = sources(base, name)[1]
    if (idx["source"], idx["size"], idx["mtime"]) != (
            str(src.resolve()), src.stat().st_size, src.stat().st_mtime_ns):
        raise ValueError("Data changed: choose a new --cache directory")
    arr = np.concatenate([np.load(folder / f'{i}.npy', mmap_mode='r')
                          for i in range(idx['parts'])])
    selected, clips, paths = [], [], []
    pos = 0
    for path, label, v, a, frames in idx["clips"]:
        names = frames[:limit] if limit else frames
        selected.extend(range(pos, pos+len(names)))
        pos += len(frames)
        paths.extend(path + '/' + s for s in names)
        # Воссоздаём поля исходных DataGroup и DataSample, нужные Accuracy.
        sample = SimpleNamespace(labels=label)
        clips.append(SimpleNamespace(name=path, data_samples=[sample]*len(names),
                                     labels=label, valence=v, arousal=a))
    assert len(arr) == pos and len(set(paths)) == len(paths)
    if len(selected) < len(arr):
        arr = arr[selected]
    y = np.repeat([c.labels for c in clips], [len(c.data_samples) for c in clips])
    return arr, y, clips, paths


def by_group(vec, sizes, fn):
    assert sum(sizes) == len(vec)
    return np.asarray([fn(v, axis=0) for v in np.split(vec, np.cumsum(sizes)[:-1])])


def classification(X_train, X_test, y_train, y_test, accuracy_fn, pca_dim: int = 0,
                   algorithm="LR"):
    """Обучение только на train, сохранение порядка объектов на test/valid."""
    stages = [('scale', StandardScaler())]
    if pca_dim > 0:
        stages.append(('pca', PCA(n_components=pca_dim, whiten=True,
                                   svd_solver='covariance_eigh')))
    if algorithm == 'LR':
        model = LogisticRegression(C=0.01, solver='lbfgs', max_iter=3000,
                                   class_weight='balanced', random_state=SEED)
    elif algorithm == 'HGB':
        model = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=15,
                 learning_rate=.08, l2_regularization=2., early_stopping=False,
                 random_state=SEED)
    elif algorithm == 'RBF':
        stages.append(('kernel', Nystroem(kernel='rbf', gamma=0.5/pca_dim,
                                           n_components=384, random_state=SEED)))
        model = RidgeClassifier(alpha=1., class_weight='balanced')
    else:
        raise ValueError(algorithm)
    clf = Pipeline(stages+[('classifier', model)])
    xt, yt = shuffle(X_train, y_train, random_state=SEED)
    clf.fit(xt, yt)
    del xt, yt
    y_pred = clf.predict(X_test)
    np.testing.assert_array_equal(y_test, accuracy_fn.target_all)
    prefix = accuracy_fn.experiment_name
    # Разные префиксы предотвращают перезапись рисунков в исходном Accuracy.
    for level in ['frames', 'clips']:
        accuracy_fn.experiment_name = prefix + '_' + level
        print('\n', level)
        getattr(accuracy_fn, 'by_' + level)(y_pred)
        plt.close('all')
    accuracy_fn.experiment_name = prefix
    return y_pred, clf


def evaluate(out, name, test_y, paths, clips, models):
    sizes = [len(c.data_samples) for c in clips]
    ids = [c.name for c in clips]
    report = []
    for level in ['frames', 'clips']:
        frame = level == 'frames'
        actual = test_y if frame else np.array([c.labels for c in clips])
        guesses = models if frame else {
            k: by_group(v, sizes, np.median).astype(int) for k, v in models.items()}
        write_csv(out / (level+'.csv'), ['id', 'true', *guesses],
                  zip(paths if frame else ids, actual, *guesses.values()))
        for exp, pred in guesses.items():
            metrics = classification_report(actual, pred, output_dict=True, zero_division=0)
            mat = confusion_matrix(actual, pred)
            np.savetxt(out / f'{exp}_{level}.csv', mat, fmt='%d', delimiter=',')
            (out / f'{exp}_{level}.json').write_text(json.dumps(metrics, indent=2))
            report.append([name, exp, level, len(pred), accuracy_score(actual, pred),
                           metrics['macro avg']['f1-score'], metrics['weighted avg']['f1-score']])
    write_csv(out/'scores.csv', ['dataset','model','level','n','accuracy','macro_f1','weighted_f1'], report)
    for row in report:
        print(*row, flush=True)


def regression(out, train, test, train_clips, test_clips):
    """Дополнительное задание. Одна пара непрерывных оценок на клип."""
    def aggregate(x, clips):
        sizes = [len(c.data_samples) for c in clips]
        # Те же признаки G и HOG, что в классификации.
        v = by_group(x[:, 68:], sizes, np.mean)
        return v, np.array([[c.valence, c.arousal] for c in clips])
    xt, yt = aggregate(train, train_clips)
    xv, yv = aggregate(test, test_clips)
    reg = Pipeline([('scale', StandardScaler()),
                    ('ridge', RidgeCV(alphas=[1., 10., 100., 1000., 10000.]))])
    reg.fit(xt, yt)
    yp = reg.predict(xv)
    joblib.dump(reg, out/'regression.joblib', compress=3)
    trees = ExtraTreesRegressor(n_estimators=160, max_features=.5, max_depth=12,
                                min_samples_leaf=5, random_state=SEED, n_jobs=3).fit(xt,yt)
    forest = trees.predict(xv)
    joblib.dump(trees, out/'trees.joblib', compress=3)
    evaluator = AccuracyRegression(test_clips, threshold=.1)
    np.testing.assert_allclose(evaluator.target_clips, yv, atol=1e-6)
    rows = []
    with (out/'regression.txt').open('w', encoding='utf8') as log, redirect_stdout(log):
        print("Ridge alpha", reg[-1].alpha_)
        for method, result in [('train_mean', np.tile(yt.mean(0), (len(yv),1))), ('ridge',yp), ('trees',forest)]:
            print(method)
            hits = evaluator.by_clips(yv, result)
            for k, target in enumerate(evaluator.target_names):
                errors = result[:,k]-yv[:,k]
                rows.append([method, target, hits[k], np.abs(errors).mean(),
                             np.sqrt(np.mean(errors**2))])
    write_csv(out/'regression_scores.csv', ['model','field','hit_percent','mae','rmse'], rows)
    write_csv(out/'regression.csv', ['id','true_v','true_a','pred_v','pred_a','mean_v','mean_a','trees_v','trees_a'],
              ([c.name,*target,*pred,*yt.mean(0),*tree] for c,target,pred,tree in zip(test_clips,yv,yp,forest)))


def with_changes(arr,clips):
    # 94 значения по текущему кадру и их отклонение от начала этого клипа.
    x = arr[:, :94]
    change = np.empty_like(x)
    start = 0
    for c in clips:
        end = start+len(c.data_samples)
        change[start:end] = x[start:end] - x[start:min(start+3,end)].mean(0)
        start = end
    assert start == len(x)
    return np.column_stack([x,change])


def experiment(base, cache, dest, dataset, limit, extra=False):
    name = dataset + ('_all' if not limit else '_'+str(limit))
    out = dest / name
    out.mkdir(exist_ok=True, parents=True)
    parts = ['R_train','R_test'] if dataset == 'RAVDESS' else ['O_train','O_valid']
    train, yt, tc, _ = read_split(cache, parts[0], limit, base)
    test, yv, vc, paths = read_split(cache, parts[1], limit, base)
    assert not {c.name.split('/')[0] for c in tc} & {c.name.split('/')[0] for c in vc}
    write_csv(out/'counts.csv',['split','label','clips','frames'],
              ([s,k,sum(c.labels==k for c in clips),int((labels==k).sum())]
               for s,clips,labels in [(parts[0],tc,yt),(parts[1],vc,yv)]
               for k in np.unique(labels)))
    settings = [('A',slice(0,68),0,'LR'), ('B',slice(68,94),0,'LR'),
                ('C',slice(68,None),80,'LR'), ('D',slice(68,None),80,'RBF'),
                ('E',slice(68,None),0,'LR'), ('F',None,0,'LR'),
                ('G',slice(68,None),0,'HGB')]
    if extra:
        settings = [settings[2], settings[6]]  # Полные клипы, те же C и G.
    predictions = {}
    for key,cols,dim,algo in settings:
        tr, te = ((with_changes(train,tc),with_changes(test,vc)) if key == 'F'
                  else (train[:,cols],test[:,cols]))
        print(name, key, tr.shape, te.shape, flush=True)
        fn = Accuracy(vc, experiment_name=str(out/key))
        with (out/(key+'.txt')).open('w',encoding='utf8') as log, redirect_stdout(log):
            pred, pipeline = classification(tr,te,yt,yv,fn,dim,algo)
            print('Parameters:',pipeline)
            if dim:
                print('PCA variance ratio:', pipeline['pca'].explained_variance_ratio_.sum())
        predictions[key] = pred
        joblib.dump(pipeline, out/(key+'.joblib'), compress=3)
        del pipeline,fn
        gc.collect()
    evaluate(out,name,yv,paths,vc,predictions)
    if dataset == 'OMG':
        regression(out,train,test,tc,vc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DEFAULT)
    ap.add_argument('--out', type=Path, default=ROOT/'results')
    ap.add_argument('--cache', type=Path, default=ROOT/'cache')
    ap.add_argument('--dataset',choices=['RAVDESS','OMG','both'],default='both')
    ap.add_argument('--mode',choices=['main','extra','both'],default='both')
    args = ap.parse_args()
    if os.name != 'nt':
        raise SystemExit('The original AVDBParser and the provided metadata require Windows.')
    with threadpool_limits(limits=3):
        for dataset, keys in [('RAVDESS',['R_train','R_test']),('OMG',['O_train','O_valid'])]:
            if args.dataset not in ('both',dataset):
                continue
            if args.mode == 'extra' and dataset != 'OMG':
                continue
            for name in keys:
                extract(args.data.resolve(),name,args.cache)
            if args.mode != 'extra':
                experiment(args.data.resolve(),args.cache,args.out,dataset,50)
            if dataset == 'OMG' and args.mode != 'main':
                experiment(args.data.resolve(),args.cache,args.out,dataset,0,extra=True)


if __name__ == '__main__':
    main()
