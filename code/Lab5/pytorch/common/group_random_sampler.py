"""Ordered windows on the available frames. No wrapping or cross-clip padding."""
import numpy as np


class GroupRandomSampler:
    def __init__(self,counts,depth,step_size_for_samples):
        self.counts=np.asarray(counts,dtype=np.int64)
        if depth<2 or min(self.counts)<depth or step_size_for_samples<1:
            raise ValueError('Invalid depth or stride for these clips')
        self.depth=depth
        self.starts=self.counts.cumsum()-self.counts
        self.step=np.minimum(step_size_for_samples,(self.counts-1)//(depth-1))
        self.last=self.counts-1-(depth-1)*self.step

    def indices(self,offsets):
        offsets=np.asarray(offsets).reshape(len(self.counts),-1)
        assert np.all(offsets>=0) and np.all(offsets<=self.last[:,None])
        return (self.starts[:,None,None]+offsets[:,:,None]+
                self.step[:,None,None]*np.arange(self.depth))

    def training(self,rng):
        # Uniform random valid start, including the rightmost start.
        return self.indices(np.floor(rng.random(len(self.last))*(self.last+1)).astype('int64'))[:,0]

    def validation(self,k):
        # Equal relative positions in every clip. Repeated windows retain equal weights.
        return self.indices(np.rint(self.last[:,None]*np.linspace(0,1,k)).astype('int64'))

