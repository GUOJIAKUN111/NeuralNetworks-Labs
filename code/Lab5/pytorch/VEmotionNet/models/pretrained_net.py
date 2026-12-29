"""VEmotionNet, assignment 5: true spatiotemporal convolution."""
from torch import nn


class CNNNet(nn.Module):
    def __init__(self, num_classes=2, depth=8, data_size=None):
        super().__init__()
        self.depth = depth
        layers=[]
        cin=1
        for i,cout in enumerate((16,32,64,96)):
            kernel,stride,pad=((3,5,5),(1,3,3),(1,2,2)) if i==0 else (3,2,1)
            layers += [nn.Conv3d(cin,cout,kernel,stride,pad,bias=False),
                       nn.BatchNorm3d(cout),nn.ReLU(inplace=True)]
            cin=cout
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool3d((1,2,2)),nn.Flatten(),
                                nn.Dropout(.25),nn.Linear(384,num_classes))
        nn.init.normal_(self.head[-1].weight,std=.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or x.shape[2]!=self.depth:
            raise ValueError('Expected [N,1,T,H,W]')
        return self.head(self.features(x))

