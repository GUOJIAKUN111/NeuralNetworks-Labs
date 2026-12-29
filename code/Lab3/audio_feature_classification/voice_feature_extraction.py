"""Адаптер для SMILEapi из пакета opensmile 2.5.1. Без записи в каталог данных."""
from pathlib import Path
from importlib import metadata, util
import wave
import hashlib
import math
import numpy as np
from scipy.signal import resample_poly

CONFIGS = {
    "GeMAPS": "gemaps/v01b/GeMAPSv01b.conf",
    "eGeMAPS": "egemaps/v02/eGeMAPSv02.conf",
    "emobase": "emobase/emobase.conf",
}
DIMS = {"GeMAPS": 62, "eGeMAPS": 88, "emobase": 988, "lld": 25}


def core_dir():
    dist = metadata.distribution("opensmile")
    if dist.version != "2.5.1":
        raise RuntimeError("Install the pinned opensmile version 2.5.1")
    return Path(dist.locate_file("opensmile/core")).resolve()


def native_api():
    # Загружаем только предоставленную пакетом обёртку DLL.
    spec = util.spec_from_file_location("smile_api", core_dir()/"lib.py")
    lib = util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib.OpenSMILE


def read_pcm(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        if w.getsampwidth() != 2 or ch not in (1,2) or not n:
            raise ValueError(path)
        raw = w.readframes(n)
    x = np.frombuffer(raw, "<i2").reshape(n,ch).astype(np.float64).mean(1)
    if sr != 16000:
        g = math.gcd(sr,16000)
        x = resample_poly(x,16000//g,sr//g)
    pcm = np.clip(np.rint(x),-32768,32767).astype("<i2").tobytes()
    return pcm, (sr,ch,n,hashlib.sha256(pcm).hexdigest())


class OpenSMILE:
    def __init__(self, root_dir, config_path):
        self.root = Path(root_dir)
        self.config = Path(config_path)
        self.api = native_api()

    def process(self, wav_path, level="func", names=False):
        pcm = wav_path if isinstance(wav_path, bytes) else read_pcm(wav_path)[0]
        shared = self.root/"config"/"shared"
        opts = {"source": shared/"standard_external_wave_input.conf.inc",
                "sampleRate":16000, "nBits":16, "sinkLevel":level,
                "sink":shared/"standard_external_data_output_single.conf.inc",
                "bufferModeRbConf":shared/"BufferModeRb.conf.inc",
                "frameModeFunctionalsConf":shared/"FrameModeFunctionals.conf.inc"}
        s = self.api()
        s.initialize(str(self.config), options=opts, loglevel=1)
        try:
            if names:
                return [s.external_sink_get_element_name("extsink",i)
                        for i in range(s.external_sink_get_num_elements("extsink"))]
            frames = []
            s.external_sink_set_callback_ex("extsink",lambda data,meta: frames.append(data.copy()))
            s.external_audio_source_write_data("extsource",pcm)
            s.external_audio_source_set_eoi("extsource")
            s.run()
            if not frames:
                raise ValueError(f"No output from {self.config}")
            x = np.concatenate(frames)
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite value from {self.config}")
            if level == "func" and len(x) != 1:
                raise ValueError("Expected one vector per clip")
            return x[0] if level=="func" else x
        finally:
            s.free()


_engines = {}


def process_one(task):
    path, root, configs = task
    pcm, meta = read_pcm(path)
    outputs = {}
    for key, conf in configs.items():
        if conf not in _engines:
            _engines[conf] = OpenSMILE(root, conf)
        engine = _engines[conf]
        outputs[key] = engine.process(pcm, "lld" if key=="lld" else "func")
        if outputs[key].shape[-1] != DIMS[key]:
            raise ValueError((path, key,outputs[key].shape))
    return meta, outputs
