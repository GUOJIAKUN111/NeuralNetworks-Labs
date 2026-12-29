"""Small CPU checks. No data required."""
import numpy as np
import torch
from pytorch.common.image_processor import TorchImageProcessor
from pytorch.common.group_random_sampler import GroupRandomSampler
from pytorch.VEmotionNet.models.pretrained_net import CNNNet
from pytorch.common.losses import TotalLoss

torch.manual_seed(1234)
sizes=np.array([8,15,28,29,56,57,324])
for requested in (1,2,4,8):
    sampler=GroupRandomSampler(sizes,8,requested)
    for windows in [sampler.validation(5),sampler.training(np.random.default_rng(1))[:,None,:]]:
        for i,w in enumerate(windows):
            assert w.min()>=sizes[:i].sum() and w.max()<sizes[:i+1].sum()
            assert np.all(np.diff(w,axis=1)==min(requested,(sizes[i]-1)//7))
    assert sampler.validation(5)[-1,-1,-1]==sizes.sum()-1
p=TorchImageProcessor(use_random_crop=True,use_mirroring=True)
src=torch.randint(0,256,(4,1,72,72),dtype=torch.uint8).expand(-1,8,-1,-1)
x=p.batch(src).unsqueeze(1)
assert x.shape==(4,1,8,64,64) and torch.equal(x[:,:,0],x[:,:,7])
net=CNNNet()
print('Parameters',sum(p.numel() for p in net.parameters()))
for i,layer in enumerate(net.features):
    x=layer(x)
    if i%3==2: print('Block',i//3+1,tuple(x.shape))
out=net.head(x)
assert out.shape==(4,2)
loss=TotalLoss({'MSE':{'w':1.},'CCC':{'w':.08}})(out,torch.rand(4,2))
loss.backward()
assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
assert sum(isinstance(m,torch.nn.Conv3d) for m in net.modules())==4
print('Passed: ordered windows, common crop, Conv3d, output, gradient')

