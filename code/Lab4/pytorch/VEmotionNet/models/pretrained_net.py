"""Two-output spatial CNN for Task 4. No external initialization needed."""
import torch
from torch import nn


class CNNNet(nn.Module):
    def __init__(self, num_classes=2, depth=1, data_size=None, emb_name=None, pretrain_weight=None):
        super().__init__()
        if num_classes != 2 or depth != 1:
            raise ValueError('Single-frame valence/arousal regression only')
        layers = []
        in_channels = 1
        for width in (24, 48, 96, 128):
            layers.extend([nn.Conv2d(in_channels,width,3,stride=2,padding=1,bias=False),
                           nn.BatchNorm2d(width),nn.ReLU(inplace=True)])
            in_channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Dropout(.20),nn.Linear(512,2))
        nn.init.normal_(self.head[-1].weight, std=.01)
        nn.init.constant_(self.head[-1].bias,0.)
        if pretrain_weight:
            self.load_state_dict(torch.load(pretrain_weight,map_location='cpu',weights_only=True))

    def forward(self,data):
        return self.head(self.features(data))

