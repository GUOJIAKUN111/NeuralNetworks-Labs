"""Build a compact unpadded cache. Labels are in original OMG order (arousal, valence)."""
import csv,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.audio_processor import AudioProcessor


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))


def write(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def prepare(root,cache,cfg,split):
    base=Path(root)/'OMGEmotionChallenge'/('omg_'+split.title()+'Videos')
    meta=base/(split+'_data_with_landmarks.txt')
    cache.mkdir(parents=True,exist_ok=True)
    specfile=cache/(split+'.npy')
    info=cache/(split+'.csv')
    stamp=cache/(split+'.ready')
    audio=cfg['preproc']['audio']
    signature=sha(meta)+json.dumps([audio,cfg['parser'],'v1'],sort_keys=True)
    if stamp.exists() and stamp.read_text()==signature and specfile.exists() and info.exists():
        return
    stamp.write_text('building')
    data=AVDBParser(str(base/'frames'),str(meta),ungroup=False,read_landmarks=False,**cfg['parser']).get_data()
    proc=AudioProcessor(**audio)
    print(split,len(data),'clips',flush=True)
    def extract(item):
        key=Path(item.folder_rel_path).relative_to(base/'frames').as_posix()
        wav=base/'wave'/(key+'.wav')
        assert wav==Path(item.wav_rel_path)==Path(item.data_samples[0].wav_rel_path)
        spec,sr,n=proc.process(wav)
        return dict(clip=key,arousal=item.valence,valence=item.arousal,rate=sr,samples=n,
                    seconds=n/sr,T=len(spec),wav_sha256=sha(wav)),spec
    rows=[]; features=[]
    with ThreadPoolExecutor(4) as pool:
        for r,x in pool.map(extract,data):
            rows.append(r);features.append(x)
            if len(rows)%400==0:print(split,len(rows),flush=True)
    assert len(set(r['clip'] for r in rows))==len(rows)
    write(info,rows)
    np.save(specfile,np.concatenate(features))
    stamp.write_text(signature)
    print(split,'ready',sum(r['T'] for r in rows),flush=True)


if __name__=='__main__':
    cfg=yaml.safe_load(Path('config.yml').read_text(encoding='utf8'))
    for s in ('valid','train'):
        prepare(cfg['dataset']['server'],Path(sys.argv[1]),cfg,s)

