"""Независимая проверка результатов. Требуется scikit-learn."""
from pathlib import Path
import csv
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from data_visualization.t_sne.tsne import TSNE, joint_probabilities

torch.set_num_threads(2)
torch.manual_seed(5)
x = torch.randn(12, 4, dtype=torch.float64)
p = joint_probabilities(x, 4)
assert torch.allclose(p, p.T) and p.diag().max() == 0 and abs(p.sum()-1) < 1e-12
model = TSNE(len(x))
with torch.no_grad():
    model.logits.weight.normal_()
i, j = torch.where(~torch.eye(len(x), dtype=torch.bool))
assert torch.allclose(model(p), model(p[i,j], i, j))
loss = model(p)
loss.backward()
with torch.no_grad():
    y = model.logits.weight
    w = (1 + (y[:, None] - y[None, :]).square().sum(2)).reciprocal()
    w.fill_diagonal_(0)
    a = (p - w/w.sum()) * w
    predicted = 4 * (a.sum(1,keepdim=True)*y - a @ y)
    torch.testing.assert_close(y.grad, predicted, atol=1e-10, rtol=1e-9)
print("OK: P, KL, pair interface and analytic gradient")
base = Path(__file__).resolve().parent / "results"
def read(name):
    with (base/name).open(encoding='utf8') as f:
        return list(csv.reader(f))[1:]

features = read("features.csv")
maps = read("maps.csv")
assert [r[1] for r in features] == [r[0] for r in maps]
actors = np.array([r[0] for r in features])
labels = np.array([int(r[2]) for r in features])
assert len(set(actors)) == 20 and sum(int(r[3]) for r in features) == 8893
assert list(np.unique(labels, return_counts=True)[1]) == [160, 160]
values = np.array([r[4:] for r in features], dtype=float)
coords = np.array([r[1:] for r in maps], dtype=float)
for row in read("metrics.csv"):
    name, method, seed = row[:3]
    z = StandardScaler().fit_transform(values[:, :68] if name == 'F0' else values[:, 68:])
    if method == 'PCA':
        y = coords[:, :2] if name == 'F0' else coords[:, 4:6]
        np.testing.assert_allclose(abs(PCA(2, svd_solver="full").fit_transform(z)), abs(y), atol=1e-8)
    elif method == 't-SNE':
        xy = read(f"{name}_tsne_{seed}.csv")
        assert [r[0] for r in xy] == [r[1] for r in features]
        y = np.array([r[1:] for r in xy], dtype=float)
        if seed == '42':
            np.testing.assert_allclose(y, coords[:, 2:4] if name == 'F0' else coords[:, 6:])
        assert float(row[-1]) < float(row[-2])
        p = joint_probabilities(z).numpy()
        q = 1/(1+euclidean_distances(y, squared=True))
        np.fill_diagonal(q,0)
        q /= q.sum()
        nz = p>0
        assert abs(np.sum(p[nz]*np.log(p[nz]/q[nz]))-float(row[-1])) < 1e-8
    else:
        y = z
    assert abs(silhouette_score(y, labels) - float(row[3])) < 1e-8
    d = euclidean_distances(y)
    d[actors[:,None]==actors[None,:]] = np.inf
    rate = np.mean(labels[np.argsort(d)[:,:5]] == labels[:,None])
    assert abs(rate-float(row[4])) < 1e-8
    if method != "original":
        assert abs(trustworthiness(z, y, n_neighbors=5)-float(row[5])) < 1e-8
    print("OK:",name,method,seed)
print("All checks passed.")
