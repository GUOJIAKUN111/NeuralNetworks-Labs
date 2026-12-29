"""Unit tests, no course data required."""
import numpy as np
import torch
from pytorch.common.image_processor import TorchImageProcessor
from pytorch.common.losses import ccc,TotalLoss
from pytorch.VEmotionNet.models.pretrained_net import CNNNet

torch.manual_seed(1234)
x=np.arange(72**2,dtype=np.uint8).reshape(72,72)
p=TorchImageProcessor()
np.testing.assert_allclose(p.process(x)[0],(x[4:68,4:68].astype(float)-127.5)/127.5,atol=1e-7)
a=TorchImageProcessor(use_mirroring=True,use_random_crop=True)
aug=a.batch(torch.from_numpy(np.stack([x]*32)))
assert aug.shape==(32,1,64,64) and aug.abs().max()<=1
assert len(aug.flatten(1).unique(dim=0))>1
net=CNNNet()
assert sum(t.numel() for t in net.parameters())==164266
out=net(aug)
assert out.shape==(32,2)
y=torch.randn_like(out)
np.testing.assert_allclose(ccc(y,y).numpy(),[1,1],atol=1e-6)
centered=y-y.mean(0)
np.testing.assert_allclose(ccc(centered,-centered).numpy(),[-1,-1],atol=1e-6)
assert torch.isfinite(ccc(y*0,y*0)).all()
term=TotalLoss({'CCC':{'w':1}})(out,y)
expected=[]
for u,v in zip(out.detach().T.double().numpy(),y.T.double().numpy()):
    cov=np.cov(u,v,bias=True)
    expected.append(1-2*cov[0,1]/(cov.trace()+(u.mean()-v.mean())**2))
np.testing.assert_allclose(term.item(),np.mean(expected),atol=1e-6)
term.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
print('OK: crop, augmentation, output shape, parameter count, CCC, backward')

