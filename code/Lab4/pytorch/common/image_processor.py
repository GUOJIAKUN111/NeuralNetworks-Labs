"""Face crops supplied by OMG. The cached representation contains no augmentation."""
import cv2
import numpy as np
import torch
from torchvision.transforms import functional as TF


class TorchImageProcessor:
    def __init__(self, image_size=72, is_color=False, mean=127.5, scale=1/127.5,
                 crop_size=64, pad=0, color="BGR", use_cutout=False,
                 use_mirroring=False, use_random_crop=False, use_center_crop=True,
                 use_random_gray=False):
        self.size = image_size["width"] if isinstance(image_size, dict) else image_size
        self.crop = crop_size or self.size
        self.mean, self.scale = mean, scale
        self.mirror, self.random = use_mirroring, use_random_crop
        self.color, self.order = is_color, color
        self.pad, self.gray, self.cutout = pad, use_random_gray, use_cutout
        if not 0 < self.crop <= self.size + 2*pad:
            raise ValueError("Invalid crop")

    def decode(self, image_path):
        if isinstance(image_path, np.ndarray):
            im = image_path
        else:
            im = cv2.imread(str(image_path), cv2.IMREAD_COLOR if self.color else cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise OSError(image_path)
        if not self.color and im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if self.color and self.order == "RGB":
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def batch(self, x):
        """BCHW uint8 -> normalized BCHW. Independent offsets and flips per frame."""
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if self.pad:
            x = TF.pad(x, self.pad, padding_mode='reflect')
        n, c, h, w = x.shape
        k, dev = self.crop, x.device
        if self.random or self.mirror:
            base = torch.arange(k, device=dev, dtype=torch.int32)
            def offset(d):
                if self.random:
                    return torch.randint(d-k+1, (n,1), device=dev, dtype=torch.int32)
                return (d-k)//2
            rows = base + offset(h)
            cols = torch.where(torch.rand(n,1,device=dev)<.5, k-1-base, base) if self.mirror else base
            idx = rows[...,None]*w + (cols + offset(w)).unsqueeze(-2)
            x = x.flatten(2).gather(2, idx.reshape(n,1,-1).long().expand(-1,c,-1)).reshape(n,c,k,k)
        else:
            x = TF.center_crop(x, [k,k])
        if self.gray and c == 3:
            x = torch.where(torch.rand(n,1,1,1,device=dev)<.15, TF.rgb_to_grayscale(x), x)
        x = (x.float()-self.mean)*self.scale
        if self.cutout:
            x = TF.erase(x, k//3, k//3, k//5, k//5, 0.)
        return x

    def process(self, image_path):
        x = torch.from_numpy(self.decode(image_path))
        if x.ndim == 3:
            x = x.permute(2,0,1)
        return self.batch(x.unsqueeze(0))[0].numpy()

