"""Course log-Mel transform using SciPy and NumPy instead of the legacy librosa API."""
import math
import numpy as np
from scipy import signal,fft
from scipy.io import wavfile


def mel_filters(rate,nfft,bands,fmin,fmax):
    # Slaney scale: linear below 1 kHz, logarithmic above.
    spacing=200/3
    logstep=np.log(6.4)/27
    def mel(f):
        return f/spacing if f<1000 else 15+np.log(f/1000)/logstep
    m=np.linspace(mel(fmin),mel(fmax or rate/2),bands+2)
    f=np.where(m<15,m*spacing,1000*np.exp((m-15)*logstep))
    hz=np.fft.rfftfreq(nfft,1/rate)
    ramp=f[:,None]-hz[None,:]
    delta=np.diff(f)[:,None]
    weights=np.maximum(0,np.minimum(-ramp[:-2]/delta[:-1],ramp[2:]/delta[1:]))
    weights*=2/(f[2:]-f[:-2])[:,None]
    return weights.astype(np.float32)


class AudioProcessor:
    def __init__(self,type,sampling_rate,max_wave_value,sfft,mel):
        self.rate=sampling_rate
        self.scale=max_wave_value
        self.nfft=sfft['filter_length']
        self.hop=sfft['hop_length']
        assert self.nfft==sfft['win_length'] and type=='mel'
        self.window=signal.windows.hann(self.nfft,sym=False).astype('f')
        self.filters=mel_filters(self.rate,self.nfft,mel['n_mel_channels'],mel['mel_fmin'],mel['mel_fmax'])

    def process(self,path):
        sr,x=wavfile.read(path)
        if x.ndim!=1 or x.dtype!=np.int16 or not len(x):
            raise ValueError(f'Expected mono PCM16: {path}')
        g=math.gcd(sr,self.rate)
        y=signal.resample_poly(x.astype('f')/self.scale,self.rate//g,sr//g)
        y[1:]=y[1:]-.97*y[:-1]
        frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,self.nfft//2),self.nfft)[::self.hop]
        amplitude=np.abs(fft.rfft(frames*self.window,axis=1))
        db=20*np.log10(np.maximum(amplitude@self.filters.T,1e-5))
        spec=np.clip(.08*(db+100)-4,-4,4)
        assert len(spec)==len(y)//self.hop+1 and np.isfinite(spec).all()
        return spec,sr,len(x)

