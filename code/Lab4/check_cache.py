"""Check the independent source manifests, cached order, pixels and label pairs."""
import sys, csv, hashlib
from pathlib import Path
import numpy as np


def check(root,cache,s):
    base=root/'OMGEmotionChallenge'/('omg_'+s.title()+'Videos')
    meta=base/(s+'_data_with_landmarks.txt')
    source={}
    with meta.open(encoding='utf8') as f:
        for line in f:
            k,v,a,_=line.split(None,3)
            k=k.replace(chr(92),'/')
            assert k not in source
            source[k]=float(v),float(a)
    x=np.load(cache/(s+'.npy'),mmap_mode='r')
    hashes=set()
    with (cache/(s+'.csv')).open(encoding='utf8') as f:
        for i,r in enumerate(csv.DictReader(f)):
            assert source.pop(r['frame'])==(float(r['valence']),float(r['arousal']))
            sig=hashlib.blake2b(x[i],digest_size=16).hexdigest()
            assert sig==r['pixel_hash']
            hashes.add(sig)
    assert not source and len(x)==i+1
    print(s,len(x),'rows verified,',len(hashes),'unique resized images')
    return hashes


if __name__=='__main__':
    tr,va=[check(Path(sys.argv[1]),Path(sys.argv[2]),s) for s in ('train','valid')]
    print('Shared pixel hashes:',len(tr & va))
    assert not tr & va

