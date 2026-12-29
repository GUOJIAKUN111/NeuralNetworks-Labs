"""Точная t-SNE. P и Q нормируются по всем упорядоченным парам i != j."""
import torch
from torch import nn


def joint_probabilities(x, perplexity=30.0, steps=60):
    """Подбираем точность каждой строки по энтропии двоичным поиском."""
    x = torch.as_tensor(x, dtype=torch.float64)
    n = len(x)
    if not 1 < perplexity < n - 1:
        raise ValueError("Expected 1 < perplexity < n-1")
    mask = ~torch.eye(n, dtype=torch.bool)
    d2 = torch.cdist(x, x).square()[mask].view(n, n - 1)
    goal = x.new_tensor(perplexity).log()
    lo, hi = x.new_zeros(n, 1), x.new_full((n, 1), torch.inf)
    beta = x.new_ones(n, 1)
    for _ in range(steps):
        logp = (-beta * d2).log_softmax(1)
        entropy = -(logp.exp() * logp).sum(1, keepdim=True)
        too_wide = entropy > goal
        lo = torch.where(too_wide, beta, lo)
        hi = torch.where(too_wide, hi, beta)
        beta = torch.where(hi.isinf(), 2 * beta, (lo + hi) / 2)
    if (entropy - goal).abs().max() > 1e-6:
        raise ValueError("Perplexity unreachable: check repeated observations")
    cond = x.new_zeros(n, n)
    cond[mask] = logp.exp().flatten()
    return (cond + cond.T) / (2 * n)


class TSNE(nn.Module):
    def __init__(self, n_points, n_dim=2):
        super().__init__()
        self.n_points, self.n_dim = n_points, n_dim
        self.logits = nn.Embedding(n_points, n_dim, dtype=torch.float64)
        nn.init.normal_(self.logits.weight, std=1e-4)

    def forward(self, pij, i=None, j=None):
        # Поддерживаются матрица P и исходный интерфейс со списком всех пар.
        y = self.logits.weight
        if i is None:
            d2 = torch.cdist(y, y, compute_mode="donot_use_mm_for_euclid_dist").square()
            weights = (1 + d2).reciprocal() * (1 - torch.eye(len(y), device=y.device, dtype=y.dtype))
        else:
            if len(i) != len(y) * (len(y) - 1):
                raise ValueError("Exact normalization requires all off-diagonal pairs")
            weights = (1 + (y[i] - y[j]).square().sum(1)).reciprocal()
        q = weights / weights.sum()
        # P_ii = Q_ii = 0; вклад нулевой вероятности равен нулю.
        return (torch.special.xlogy(pij, pij) - pij * q.clamp_min(1e-300).log()).sum()
