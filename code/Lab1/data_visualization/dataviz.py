"""Лабораторная работа 1. RAVDESS: отвращение и удивление."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import cdist
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from data_visualization.t_sne.tsne import TSNE as torchTSNE, joint_probabilities
from data_visualization.t_sne.wrapper import Wrapper

COLORS = ["#136C82", "#C34E28"]
NAMES = ["Отвращение", "Удивление"]
GEOM = ["lip_gap", "mouth_width", "mouth_height", "eye_opening",
        "brow_eye", "nose_upper_lip", "inner_brows", "nose_chin"]
SEEDS = [42, 123, 2026]


def get_data(dataset_root, file_list, max_num_clips=0):
    parser = AVDBParser(str(dataset_root), str(file_list), max_num_clips=max_num_clips,
                        ungroup=False, load_image=False)
    return parser.get_data()


def geometry(p):
    """Восемь расстояний, нормированных на расстояние между центрами глаз."""
    scale = np.linalg.norm(p[:, 36:42].mean(1) - p[:, 42:48].mean(1), axis=1)
    if np.any(scale < 1e-6) or not np.isfinite(p).all():
        raise ValueError("Invalid landmarks")

    def d(i, j):
        return np.linalg.norm(p[:, i] - p[:, j], axis=1) / scale

    eyes = (d(37, 41) + d(38, 40) + d(43, 47) + d(44, 46)) / 4
    brows = (d(19, 37) + d(24, 44)) / 2
    return np.column_stack([d(62, 66), d(48, 54), d(51, 57), eyes,
                            brows, d(33, 51), d(21, 22), d(30, 8)])


def calc_features(data):
    """Одна строка на клип, без подстановки метки в признаки."""
    base, dynamic, meta = [], [], []
    for clip in data:
        if clip.labels not in (7, 8):
            continue
        frames = sorted(clip.data_samples, key=lambda s: int(Path(s.img_rel_path).stem))
        assert all(s.labels == clip.labels for s in frames)
        p = np.asarray([s.landmarks for s in frames], dtype=np.float64)
        # F0: расстояния до точки на носу из исходного dataviz.py.
        base.append(np.linalg.norm(p - p[:, 30:31], axis=2).mean(0))
        # F1: типичная геометрия и амплитуда изменений в пределах клипа.
        lo, med, hi = np.quantile(geometry(p), [0.1, 0.5, 0.9], axis=0)
        dynamic.append(np.r_[med, hi - lo])
        folder = Path(clip.folder_rel_path)
        meta.append([folder.parent.name, folder.name, clip.labels, len(p)])
    return {"F0": np.stack(base), "F1": np.stack(dynamic)}, meta


def run_tsne(feat, seed, cuda, epochs):
    torch.manual_seed(seed)
    p = joint_probabilities(feat, 30)
    model = torchTSNE(len(feat), 2)
    history = Wrapper(model, cuda=cuda, epochs=epochs, lr=1.).fit(p)
    return model.logits.weight.detach().cpu().numpy().copy(), history


def run_pca(z):
    centered = z - z.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    variance = singular ** 2
    return centered @ vt[:2].T, (variance[:2] / variance.sum()).tolist()


def trustworthiness(z, xy, n_neighbors=5):
    n, k = len(z), n_neighbors
    def order(points):
        distances = cdist(points, points)
        np.fill_diagonal(distances, np.inf)
        return distances.argsort(axis=1)
    ranks = order(z).argsort(axis=1) + 1
    new = order(xy)[:, :k]
    penalty = np.maximum(0, np.take_along_axis(ranks, new, axis=1) - k)
    return 1 - 2 * penalty.sum() / (n * k * (2 * n - 3 * k - 1))


def silhouette_score(z, target):
    # Два класса, по несколько наблюдений в каждом.
    dist = cdist(z, z)
    same = target[:, None] == target[None, :]
    a = (dist * same).sum(1) / (same.sum(1) - 1)
    b = (dist * ~same).sum(1) / (~same).sum(1)
    return ((b - a) / np.maximum(a, b)).mean()


def scores(z, target, actors):
    # Доля соседей той же эмоции среди пяти ближайших из других актёров.
    dist = cdist(z, z)
    dist[actors[:, None] == actors[None, :]] = np.inf
    neighbors = np.argsort(dist, axis=1)[:, :5]
    return [silhouette_score(z, target), (target[neighbors] == target[:, None]).mean()]


def save_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def draw(projections, target, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), layout="constrained")
    for ax, (key, coords) in zip(axes.flat, projections.items()):
        for k in range(2):
            pts = coords[target == 7 + k]
            ax.scatter(*pts.T, s=21, color=COLORS[k], alpha=.74,
                       label=NAMES[k], edgecolor="white", linewidth=.35)
        ax.set_title(key, loc="left", fontweight="bold", fontsize=12, color="#173351")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors="#516477")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=2, frameon=False)
    fig.savefig(out / "projections.png", dpi=210)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(r"D:\NeuralNetworksData\NeuralNetworksData\data.part1\Ryerson"))
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--epochs", type=int, default=750)
    args = ap.parse_args()
    if sys.platform != "win32":
        raise SystemExit("Use Windows: the supplied AVDBParser groups Windows paths.")
    torch.set_num_threads(2)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    features, meta = calc_features(get_data(args.data / "Video", args.data / "train_data_with_landmarks.txt"))
    target = np.array([r[2] for r in meta])
    actors = np.array([r[0] for r in meta])
    print("Clips, frames:", [(k, int(sum(target == k)), sum(r[3] for r in meta if r[2] == k)) for k in (7, 8)])
    assert len(set(r[1] for r in meta)) == len(meta) and len(set(actors)) > 1
    info = dict(seeds=SEEDS, epochs=args.epochs, device=args.device, perplexity=30, lr=1,
                actors=len(set(actors)), clips=len(meta), frames=sum(r[3] for r in meta))
    rows, maps, curves = [], {}, {}
    for name, raw in features.items():
        std = raw.std(0)
        z = (raw - raw.mean(0)) / np.where(std > 1e-12, std, 1.)
        rows.append([name, "original", "", *scores(z, target, actors), "", "", "", ""])
        start = perf_counter()
        xy, explained = run_pca(z)
        elapsed = perf_counter() - start
        info[name + "_explained"] = explained
        maps[name + "  /  PCA"] = xy
        rows.append([name, "PCA", "", *scores(xy, target, actors),
                     trustworthiness(z, xy, n_neighbors=5), elapsed, "", ""])
        for seed in SEEDS:
            start = perf_counter()
            xy, hist = run_tsne(z, seed, args.device == "cuda", args.epochs)
            elapsed = perf_counter() - start
            rows.append([name, "t-SNE", seed, *scores(xy, target, actors),
                         trustworthiness(z, xy, n_neighbors=5), elapsed, hist[0], hist[-1]])
            print(rows[-1], flush=True)
            curves[f"{name}_{seed}"] = hist
            if seed == SEEDS[0]:
                maps[name + "  /  t-SNE"] = xy
            save_csv(out / f"{name}_tsne_{seed}.csv", ["clip", "x", "y"],
                     ([r[1], *v] for r, v in zip(meta, xy)))
    save_csv(out / "metrics.csv", ["features", "method", "seed", "silhouette", "same_other_actor_5",
                                    "trustworthiness_5", "seconds", "kl_start", "kl_end"], rows)
    save_csv(out / "loss.csv", ["step", *curves], zip(range(args.epochs + 1), *curves.values()))
    save_csv(out / "features.csv", ["actor", "clip", "label", "frames"] +
             [f"nose_{j}" for j in range(68)] + [a + b for a in ("median_", "range_") for b in GEOM],
             ([*r, *a, *b] for r, a, b in zip(meta, *features.values())))
    save_csv(out / "maps.csv", ["clip"] + [k + axis for k in maps for axis in ["_x", "_y"]],
             ([r[1], *v] for r, v in zip(meta, np.column_stack(list(maps.values())))))
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    draw(maps, target, out)
    fig, ax = plt.subplots(figsize=(9, 3.25), layout="constrained")
    for name, c in zip(features, COLORS):
        values = np.stack([curves[f"{name}_{s}"] for s in SEEDS])
        ax.fill_between(range(args.epochs + 1), values.min(0), values.max(0), color=c, alpha=.16)
        ax.plot(values.mean(0), label=name, color=c, lw=2)
    ax.set(xlabel="Шаг Adam", ylabel="KL(P ‖ Q)", xscale="symlog", xlim=(0, args.epochs))
    ax.set_xticks([0, 2, 5, 10, 25, 50, 100, 250, args.epochs], [0, 2, 5, 10, 25, 50, 100, 250, args.epochs])
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "kl.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
