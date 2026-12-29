import torch
from torch import nn


def ccc(pred, target):
    """Tzirakis et al., arXiv:1704.08619, Eq. 3. One CCC per column."""
    mu, nu = pred.mean(0), target.mean(0)
    u, v = pred-mu, target-nu
    denom = u.square().mean(0)+v.square().mean(0)+(mu-nu).square()
    return 2*(u*v).mean(0)/denom.clamp_min(1e-8)


class TotalLoss(nn.Module):
    def __init__(self, loss_param, num_samples_per_classes=None, cuda_id=None):
        super().__init__()
        if not loss_param or set(loss_param)-{'MSE','CCC'}:
            raise ValueError(loss_param)
        self.loss_param = loss_param

    def forward(self, logits, targets, emb=None, emb_norm=None, step=None, summary_writer=None):
        pred = logits.float()
        total = 0.
        if 'MSE' in self.loss_param:
            total += self.loss_param['MSE']['w'] * (pred-targets).square().mean()
        if 'CCC' in self.loss_param:
            total += self.loss_param['CCC']['w'] * (1-ccc(pred,targets)).mean()
        return total

