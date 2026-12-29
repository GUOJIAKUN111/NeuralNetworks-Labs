"""Reconstruct every valid sliding window and check its saved prediction."""
from verify import np, Path, read, clip_info, metrics


def main():
    dense=Path('dense')
    n,y,keys=clip_info(Path('extended'),'valid')
    table=read(dense/'predictions.csv')
    summary=read(dense/'metrics.csv')
    assert len(table)==2712 and len(summary)==24
    for step in (1,2,4,8):
        stride=np.minimum(step,(n-1)//7)
        counts=n-7*stride
        for seed in (1234,2025,3407):
            name=f's{step}_r{seed}'
            raw=np.load(dense/(name+'.npy'))
            assert raw.shape==(int(counts.sum()),2)
            arrays=np.split(raw,counts.cumsum()[:-1])
            pred=np.array([a.mean(0,dtype=float) for a in arrays],dtype='f')
            # For each window of the original five-point evaluation, find its row
            # in the exhaustive sliding-window output and check both coordinates.
            five=np.load(Path('extended')/(name+'_valid.npz'))
            start=five['indices'][:,:,0]-(n.cumsum()-n)[:,None]
            chosen=np.stack([a[j] for a,j in zip(arrays,start)])
            np.testing.assert_allclose(chosen,five['raw'],atol=2e-5,rtol=1e-4)
            selected=[r for r in table if int(r['seed'])==seed and int(r['step'])==step]
            assert [r['clip'] for r in selected]==keys
            np.testing.assert_array_equal([int(r['windows']) for r in selected],counts)
            for k,axis in enumerate(('arousal','valence')):
                np.testing.assert_array_equal(np.array([float(r['pred_'+axis]) for r in selected],dtype='f'),pred[:,k])
                np.testing.assert_array_equal(np.array([float(r[axis]) for r in selected],dtype='f'),y[:,k])
                ref=next(r for r in summary if r['axis']==axis and r['model']==name)
                assert int(ref['windows'])==len(raw)
                values=metrics(y[:,k],pred[:,k])
                values['percent']=100*values['hits']/len(keys)
                for key,value in values.items():
                    np.testing.assert_allclose(float(ref[key]),value,atol=1e-7)
        print('step',step,'per model',int(counts.sum()),'windows')
    print('Passed dense verification and agreement with the five-window evaluation.')


if __name__=='__main__':
    main()

