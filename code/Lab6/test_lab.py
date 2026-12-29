"""Exact moment tests plus padding invariance on real utterances with saved networks."""
from pathlib import Path
import argparse,csv
import numpy as np
import torch
from pytorch.AEmotionNet.models.stp_net import STPNet,StatisticsPooling


def basic():
    x=torch.tensor([[[1.,3.,5.,100.],[2.,2.,5.,-33.]],[[2.,99.,99.,99.],[3.,9.,9.,9.]]],requires_grad=True)
    n=torch.tensor([3,1])
    z=StatisticsPooling()(x,n)
    torch.testing.assert_close(z,torch.tensor([[3.,3.,8/3,2.],[2.,3.,0.,0.]]))
    z.sum().backward()
    assert not x.grad[0,:,3].any() and not x.grad[1,:,1:].any()
    torch.manual_seed(1234)
    net=STPNet().eval()
    assert sum(p.numel() for p in net.parameters())==173858
    x=torch.randn(2,80,147)
    for length in (1,8,53,91,147):
        n=torch.tensor([length,147])
        out=net(x,n)
        solo=net(x[:1,:,:length])
        torch.testing.assert_close(solo,out[:1],atol=2e-6,rtol=1e-5)
        h,m=net.encode(x,n)
        assert m[0]==(length+7)//8 and h.size(1)==128
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print('OK: mean, population variance, masking, odd and unit lengths, gradients')


@torch.inference_mode()
def check(cache,save):
    with (cache/'valid.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    lengths=np.array([int(r['T']) for r in rows])
    idx=[lengths.argmin(),lengths.argmax()]
    norm=np.load('results/norm.npz')
    specs=np.load(cache/'valid.npy',mmap_mode='r')
    start=lengths.cumsum()-lengths
    seq=[torch.from_numpy(((specs[start[i]:start[i]+lengths[i]]-norm['mean'])/norm['std']).T.copy()) for i in idx]
    n=torch.tensor(lengths[idx])
    mix=torch.full((2,80,int(n.max())+128),23.)
    for i,t in enumerate(seq):mix[i,:,:t.size(1)]=t
    records=[]
    for path in sorted(Path('results').glob('*.pt')):
        mode=path.stem.rsplit('_',1)[0]
        net=STPNet(pooling=mode).eval()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        paired=net(mix,n)
        solo=torch.cat([net(t[None]) for t in seq])
        diff=(paired-solo).abs().max().item()
        torch.testing.assert_close(paired,solo,rtol=1e-5,atol=2e-6)
        records.append(dict(model=path.stem,short=int(n[0]),long=int(n[1]),padded=mix.size(-1),max_abs_diff=diff))
    assert len(records)==9
    print('Real WAV check, 9 weights, max difference',max(r['max_abs_diff'] for r in records))
    if save:
        with open('results/padding.csv','w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    basic()
    if args.cache:check(args.cache,args.save)

