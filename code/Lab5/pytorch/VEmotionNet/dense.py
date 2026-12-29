"""Supplementary check: average every valid starting position for each clip."""
from main import (argparse, Path, yaml, torch, np, prepare, load, CNNNet, TorchImageProcessor,
                  GroupRandomSampler, batches, write_csv, scores, Accuracy3D)


@torch.inference_mode()
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='config36.yml')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--cache',type=Path,default=Path('cache'))
    ap.add_argument('--weights',type=Path,default=Path('../../extended'))
    ap.add_argument('--out',type=Path,default=Path('dense_repeat'))
    args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    args.out.mkdir(exist_ok=True,parents=True)
    if any(args.out.iterdir()):raise FileExistsError('Choose an empty output directory')
    root=args.data or Path(cfg['dataset']['server'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    size=cfg['preproc']['image_size']
    prepare(root,args.cache,'valid',size)
    va=load(args.cache,'valid',device,size)
    depth=cfg['preproc']['data_frame']['depth']
    center=TorchImageProcessor(image_size=size,crop_size=cfg['preproc']['data_frame']['width'])
    net=CNNNet(depth=depth).to(device,memory_format=torch.channels_last_3d).eval()
    rows=[]; metrics=[]
    for step in cfg['sampler']['sweep']:
        sampler=GroupRandomSampler(va.counts,depth,step)
        counts=sampler.last+1
        starts=counts.cumsum()-counts
        ix=np.concatenate([a+np.arange(n)[:,None]+s*np.arange(depth)
                          for n,s,a in zip(counts,sampler.step,sampler.starts)])
        assert np.all(va.ids[ix]==np.repeat(np.arange(len(counts)),counts)[:,None])
        all_ix=torch.from_numpy(ix).to(device)
        for seed in cfg['train']['seeds']:
            name=f's{step}_r{seed}'
            net.load_state_dict(torch.load(args.weights/(name+'.pt'),map_location=device,weights_only=True))
            raw=torch.cat([net(batches(va.x,w,center)) for w in all_ix.split(128)]).cpu().numpy()
            np.save(args.out/(name+'.npy'),raw)
            z=(np.add.reduceat(raw.astype(float),starts,axis=0)/counts[:,None]).astype('f')
            original=Accuracy3D(va.keys,depth).by_clips(va.truth,z)
            sc=scores(name,'dense',va.truth,z)
            np.testing.assert_allclose(original,[s['percent'] for s in sc],atol=1e-6)
            for r,axis in zip(sc,('arousal','valence')):
                r.update(axis=axis,step=step,seed=seed,windows=len(ix),unique_frames=len(np.unique(ix)))
                metrics.append(r)
            rows.extend(dict(step=step,seed=seed,clip=k,windows=n,arousal=y[0],valence=y[1],
                             pred_arousal=p[0],pred_valence=p[1]) for k,n,y,p in zip(va.keys,counts,va.truth,z))
            print(name,len(ix),'windows',np.mean([s['CCC'] for s in sc]),flush=True)
    write_csv(args.out/'predictions.csv',rows)
    write_csv(args.out/'metrics.csv',metrics)


if __name__=='__main__':
    run()

