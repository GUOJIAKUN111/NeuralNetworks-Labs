"""AEmotionNet. Input shape [batch, 80 Mel bands, time]."""
import torch
from torch import nn


def mask_for(x,lengths):
    return torch.arange(x.shape[-1],device=x.device)[None,None,:]<lengths[:,None,None]


class StatisticsPooling(nn.Module):
    """Temporal population moments. No padded positions enter the result."""
    def __init__(self,mode='mean_var'):
        super().__init__()
        if mode not in ('mean','mean_var','mean_std'):raise ValueError(mode)
        self.mode=mode

    def forward(self,x,lengths):
        x=x.float()
        mask=mask_for(x,lengths)
        n=lengths.float()[:,None]
        mu=x.masked_fill(~mask,0).sum(-1)/n
        if self.mode=='mean':
            return torch.cat((mu,torch.zeros_like(mu)),dim=1)
        var=(x-mu.unsqueeze(-1)).masked_fill(~mask,0).square().sum(-1)/n
        second=var if self.mode=='mean_var' else torch.sqrt(var+1e-8)
        return torch.cat((mu,second),dim=1)


class TimeBlock(nn.Module):
    def __init__(self,cin,cout,k,stride):
        super().__init__()
        self.conv=nn.Conv1d(cin,cout,k,stride,padding=k//2,bias=False)
        self.norm=nn.LayerNorm(cout)
        self.act=nn.SiLU()
        self.stride=stride

    def forward(self,x,lengths):
        x=self.conv(x)
        x=self.act(self.norm(x.transpose(1,2))).transpose(1,2)
        lengths=(lengths+self.stride-1)//self.stride
        return x.masked_fill(~mask_for(x,lengths),0),lengths


class STPNet(nn.Module):
    def __init__(self,num_classes=2,depth=4,pooling='mean_var'):
        super().__init__()
        if depth!=4 or num_classes!=2:raise ValueError('Four blocks, two outputs')
        self.blocks=nn.ModuleList([TimeBlock(80,80,5,2),TimeBlock(80,96,5,2),
                                   TimeBlock(96,128,3,2),TimeBlock(128,128,3,1)])
        self.pool=StatisticsPooling(pooling)
        self.head=nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,2))

    def encode(self,x,lengths):
        x=x.masked_fill(~mask_for(x,lengths),0)
        for block in self.blocks:
            x,lengths=block(x,lengths)
        return x,lengths

    def forward(self,data,lengths=None):
        if lengths is None:
            lengths=torch.full((data.shape[0],),data.shape[-1],device=data.device,dtype=torch.long)
        return self.head(self.pool(*self.encode(data,lengths)))

