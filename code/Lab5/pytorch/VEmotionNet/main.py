"""TPU Task 5. Input axes [N,C,T,H,W]. Original parser order = OMG [arousal,valence]."""
import argparse, json, shutil, time, platform
from pathlib import Path
import numpy as np
import torch, yaml
from prepare import prepare
from dataset import metadata, scores, write_csv
from models.pretrained_net import CNNNet
from accuracy import Accuracy3D
from pytorch.common.image_processor import TorchImageProcessor
from pytorch.common.group_random_sampler import GroupRandomSampler
from pytorch.common.losses import TotalLoss


def load(cache,s,device,size):
    d=metadata(cache,s)
    numbers=np.array([int(f.rsplit('/',1)[-1].split('.')[0]) for f in d.frames])
    gaps=np.diff(numbers)[np.diff(d.ids)==0]
    assert (gaps>0).all()
    d.gaps=int((gaps>1).sum())
    d.numbers=numbers
    imgs=np.load(cache/(s+'.npy'),mmap_mode='c')
    assert imgs.shape==(len(numbers),size,size)
    d.x=torch.from_numpy(imgs).to(device)
    d.yt=torch.tensor(d.truth,device=device)
    return d


def batches(x,ix,transform):
    # T is treated as channels only while cropping, so one random transform
    # is shared by all frames in each window. Insert the grayscale axis next.
    seq=x.index_select(0,ix.flatten()).reshape(*ix.shape,*x.shape[1:])
    return transform.batch(seq).unsqueeze(1).contiguous(memory_format=torch.channels_last_3d)


@torch.inference_mode()
def predict(net,valid,windows,center,bs):
    net.eval()
    n,k,t=windows.shape
    raw=torch.cat([net(batches(valid.x,w,center)) for w in windows.reshape(-1,t).split(bs)])
    raw=raw.cpu().numpy().reshape(n,k,2)
    return raw,raw.mean(axis=1)


def experiment(cfg,tr,va,step,seed,out,weights=None):
    tc=cfg['train']
    depth=cfg['preproc']['data_frame']['depth']
    size=cfg['preproc']['image_size']
    crop=cfg['preproc']['data_frame']['width']
    bs=cfg['train_batcher']['batch']
    device=va.x.device
    name=f's{step}_r{seed}'
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=CNNNet(depth=depth).to(device,memory_format=torch.channels_last_3d)
    print(name,sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    aug=TorchImageProcessor(image_size=size,crop_size=crop,use_random_crop=True,use_mirroring=True)
    center=TorchImageProcessor(image_size=size,crop_size=crop)
    train_sampler=GroupRandomSampler(tr.counts,depth,step)
    valid_sampler=GroupRandomSampler(va.counts,depth,step)
    ids=valid_sampler.validation(cfg['sampler']['valid_windows'])
    windows=torch.from_numpy(ids).to(device)
    hist=[]
    if weights:
        net.load_state_dict(torch.load(weights/(name+'.pt'),map_location=device,weights_only=True))
        raw,pred=predict(net,va,windows,center,bs)
    else:
        loss=TotalLoss(cfg['losses'])
        opt=torch.optim.AdamW(net.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,tc['epochs'])
        use_amp=device.type=='cuda'
        scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
        selected=[]
        for epoch in range(1,tc['epochs']+1):
            start=time.perf_counter()
            net.train()
            total=torch.zeros((),device=device)
            train_ids=train_sampler.training(rng)
            selected.append(train_ids)
            idx=torch.from_numpy(train_ids).to(device)
            order=torch.tensor(rng.permutation(len(tr.keys)),device=device)
            for ix in order.split(bs):
                x=batches(tr.x,idx[ix],aug)
                target=tr.yt[ix]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=use_amp):
                    z=net(x)
                cost=loss(z,target)
                scaler.scale(cost).backward()
                scaler.step(opt)
                scaler.update()
                total+=cost.detach()*len(ix)
            avg=total.item()/len(tr.keys)
            raw,pred=predict(net,va,windows,center,bs)
            assert np.isfinite(avg) and np.isfinite(pred).all()
            a,v=scores(name,'clip',va.truth,pred)
            hist.append(dict(model=name,step=step,seed=seed,epoch=epoch,lr=opt.param_groups[0]['lr'],
                         train_loss=avg,valid_loss=loss(torch.from_numpy(pred),torch.from_numpy(va.truth)).item(),
                         valence_CCC=v['CCC'],arousal_CCC=a['CCC'],mean_CCC=(v['CCC']+a['CCC'])/2,
                         seconds=time.perf_counter()-start))
            scheduler.step()
            print(name,epoch,round(avg,5),round(hist[-1]['mean_CCC'],5),round(hist[-1]['seconds'],2),flush=True)
        torch.save(net.state_dict(),out/(name+'.pt'))
        np.savez_compressed(out/(name+'_train.npz'),indices=np.array(selected,dtype=np.int32))
    np.savez_compressed(out/(name+'_valid.npz'),indices=ids.astype(np.int32),raw=raw)
    reference=Accuracy3D(va.keys,depth).by_clips(va.truth,pred)
    sc=scores(name,'clip',va.truth,pred)
    np.testing.assert_allclose(reference,[r['percent'] for r in sc],atol=1e-6)
    return hist,pred,valid_sampler.step


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='config.yml')
    ap.add_argument('--host',default='server')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--cache',type=Path,default=Path('cache'))
    ap.add_argument('--out',type=Path,default=Path('repeat'))
    ap.add_argument('--eval',type=Path,help='Saved weights for inference')
    ap.add_argument('--sweep',action='store_true',help='Compare all steps instead of the configured single step')
    args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    root=args.data or Path(cfg['dataset'][args.host])
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise FileExistsError('Choose an empty --out')
    shutil.copyfile(args.config,out/'config.yml')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    size=cfg['preproc']['image_size']
    for s in ('train','valid'):
        prepare(root,args.cache,s,size)
    tr=load(args.cache,'train','cpu' if args.eval else device,size)
    va=load(args.cache,'valid',device,size)
    assert not set(tr.keys)&set(va.keys) and not tr.hashes&va.hashes
    info=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
              device=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU')
    for s,d in [('train',tr),('valid',va)]:
        info[s]=dict(clips=len(d.keys),frames=len(d.frames),gaps=d.gaps,manifest=(args.cache/(s+'.ready')).read_text())
        write_csv(out/(s+'_clips.csv'),[dict(clip=k,n=n,V=y[0],A=y[1]) for k,n,y in zip(d.keys,d.counts,d.truth)])
        np.save(out/(s+'_numbers.npy'),d.numbers.astype(np.int32))
    print(info,flush=True)
    steps=cfg['sampler']['sweep'] if args.sweep else [cfg['sampler']['step_size_for_samples']]
    assert not cfg['sampler']['samples_is_randomize']
    all_hist,rows,summary=[],[],[]
    for step in steps:
        for seed in cfg['train']['seeds']:
            hist,pred,used=experiment(cfg,tr,va,step,seed,out,args.eval)
            all_hist.extend(hist)
            rows.extend(dict(step=step,seed=seed,clip=k,actual_step=u,arousal=y[0],valence=y[1],
                             pred_arousal=p[0],pred_valence=p[1]) for k,u,y,p in zip(va.keys,used,va.truth,pred))
            for r,axis in zip(scores(f's{step}_r{seed}','clip',va.truth,pred),('arousal','valence')):
                r.update(axis=axis,step=step,seed=seed)
                summary.append(r)
            if all_hist:write_csv(out/'history.csv',all_hist)
            write_csv(out/'predictions.csv',rows)
            write_csv(out/'metrics.csv',summary)
    info['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0.
    (out/'run.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print('Done',info,flush=True)


if __name__=='__main__':
    main()

