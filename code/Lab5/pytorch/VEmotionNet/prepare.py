from pathlib import Path
import sys, csv, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.image_processor import TorchImageProcessor


def prepare(root, cache, split, size=72):
    base = Path(root)/'OMGEmotionChallenge'/('omg_'+split.title()+'Videos')
    meta = base/(split+'_data_with_landmarks.txt')
    cache = Path(cache)
    cache.mkdir(exist_ok=True,parents=True)
    key = hashlib.sha256()
    with meta.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            key.update(chunk)
    stamp = cache/(split+'.ready')
    token = key.hexdigest()+'-'+str(size)+'-gray-v1'
    if stamp.exists() and stamp.read_text()==token and all((cache/(split+s)).exists() for s in ['.npy','.csv']):
        return
    stamp.write_text('building')
    cv2.setNumThreads(1)
    processor = TorchImageProcessor(size)
    samples = AVDBParser(str(base/'frames'), str(meta), ungroup=True, read_landmarks=False).get_data()
    print(split,len(samples),'frames',flush=True)
    out = np.lib.format.open_memmap(cache/(split+'.npy'),mode='w+',dtype=np.uint8,shape=(len(samples),size,size))
    def decode(s):
        return processor.decode(s.img_rel_path)
    prefix = len(str(base/'frames'))+1
    with (cache/(split+'.csv')).open('w',newline='',encoding='utf8') as stream, ThreadPoolExecutor(8) as pool:
        w = csv.writer(stream)
        w.writerow(['frame','clip','valence','arousal','pixel_hash'])
        for i in range(0,len(samples),2048):
            batch = samples[i:i+2048]
            for j,(s,x) in enumerate(zip(batch,pool.map(decode,batch))):
                rel = s.img_rel_path[prefix:].replace(chr(92),'/')
                out[i+j] = x
                w.writerow([rel,rel.rsplit('/',1)[0],s.valence,s.arousal,hashlib.blake2b(x,digest_size=16).hexdigest()])
            if i%40960 == 0: print(split,i+len(batch),flush=True)
    out.flush()
    stamp.write_text(token)
    print('Ready',split,flush=True)


if __name__=='__main__':
    for split in ('valid','train'):
        prepare(sys.argv[1],sys.argv[2],split)

