"""TPU, Task 4. Run from pytorch/VEmotionNet with --config=config.yml --host=server."""
import argparse, csv, json, sys, time, shutil, platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch, yaml
from prepare import prepare
from models.pretrained_net import CNNNet
from accuracy import Accuracy
from pytorch.common.losses import TotalLoss
from pytorch.common.image_processor import TorchImageProcessor


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metadata(cache,split):
    with (cache/(split+'.csv')).open(encoding='utf8') as f:
        frames, names, y, hashes = [], [], [], set()
        for row in csv.DictReader(f):
            frames.append(row['frame'])
            names.append(row['clip'])
            y.append((float(row['valence']),float(row['arousal'])))
            hashes.add(row['pixel_hash'])
    labels = np.asarray(y,dtype=np.float32)
    assert np.isfinite(labels).all() and len(set(frames))==len(frames)
    keys, starts, ind, counts = np.unique(names,return_index=True,return_inverse=True,return_counts=True)
    order = np.argsort(starts)
    keys, starts, counts, ind = keys[order], starts[order], counts[order], np.argsort(order)[ind]
    assert np.all(ind[1:]>=ind[:-1]) and np.array_equal(labels[starts][ind],labels)
    return SimpleNamespace(frames=frames,keys=keys,starts=starts,ids=ind,counts=counts,
                           y=labels,truth=labels[starts],hashes=hashes)


def clips(data,pred):
    return (np.add.reduceat(pred.astype('float64'),data.starts,axis=0)/data.counts[:,None]).astype('float32')


def scores(name,level,y,pred):
    rows=[]
    for k,axis in enumerate(('V','A')):
        a,b=y[:,k].astype(float),pred[:,k].astype(float)
        diff=np.abs(a-b)
        coef=2*np.mean((a-a.mean())*(b-b.mean()))/(a.var()+b.var()+(a.mean()-b.mean())**2)
        hits=int((abs(y[:,k]-pred[:,k])<.1).sum())
        rows.append(dict(model=name,level=level,axis=axis,n=len(a),hits=hits,
                         percent=100*hits/len(a),MAE=diff.mean(),RMSE=np.sqrt(np.mean(diff**2)),CCC=coef))
    return rows


def evaluate(name,valid,pred):
    return scores(name,'frame',valid.y,pred)+scores(name,'clip',valid.truth,clips(valid,pred))


@torch.inference_mode()
def predict(net,images,processor,bs):
    net.eval()
    return torch.cat([net(processor.batch(x)) for x in images.split(bs)]).float().cpu().numpy()


def train(name,params,cfg,train_x,train_y,valid_x,valid,out,aug,center):
    device=train_x.device
    torch.manual_seed(cfg['seed'])
    net=CNNNet().to(device,memory_format=torch.channels_last)
    print(name,sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    loss=TotalLoss(params)
    tc=cfg['train']
    opt=torch.optim.AdamW(net.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,tc['epochs'])
    amp=device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    hist=[]
    for epoch in range(1,tc['epochs']+1):
        start=time.perf_counter()
        net.train()
        total=torch.zeros((),device=device)
        for ix in torch.randperm(len(train_x),device=device).split(tc['batch']):
            x=aug.batch(train_x.index_select(0,ix))
            target=train_y.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                z=net(x)
            cost=loss(z,target)
            scaler.scale(cost).backward()
            scaler.step(opt)
            scaler.update()
            total+=cost.detach()*len(ix)
        avg=total.item()/len(train_x)
        pred=predict(net,valid_x,center,tc['batch'])
        assert np.isfinite(avg) and np.isfinite(pred).all()
        r=evaluate(name,valid,pred)
        hist.append(dict(model=name,epoch=epoch,lr=opt.param_groups[0]['lr'],train_loss=avg,
                         val_loss=loss(torch.from_numpy(pred),torch.from_numpy(valid.y)).item(),
                         frame_V=r[0]['CCC'],frame_A=r[1]['CCC'],clip_V=r[2]['CCC'],clip_A=r[3]['CCC'],
                         seconds=time.perf_counter()-start))
        print(hist[-1],flush=True)
        sched.step()
        write_csv(out/(name+'_history.csv'),hist)
    torch.save(net.state_dict(),out/(name+'.pt'))
    return pred


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='config.yml')
    ap.add_argument('--host',default='server')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--cache',type=Path,default=Path('cache'))
    ap.add_argument('--out',type=Path,default=Path('repeat'))
    ap.add_argument('--eval',type=Path,help='Folder containing MSE.pt and CCC.pt')
    args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    root=args.data or Path(cfg['dataset'][args.host])
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise FileExistsError('Choose an empty --out folder')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    aug=TorchImageProcessor(**cfg['preproc'])
    center=TorchImageProcessor(**dict(cfg['preproc'],use_random_crop=False,use_mirroring=False))
    for split in ('valid','train'):
        prepare(root,args.cache,split,aug.size)
    trainset,valid=[metadata(args.cache,s) for s in ('train','valid')]
    tr,va=[set(k.split('/')[0] for k in d.keys) for d in (trainset,valid)]
    info=dict(train_frames=len(trainset.y),valid_frames=len(valid.y),train_clips=len(trainset.keys),
              valid_clips=len(valid.keys),train_sources=len(tr),valid_sources=len(va),
              common_sources=len(tr&va),common_pixels=len(trainset.hashes & valid.hashes),
              gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU',
              python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)
    print(info,flush=True)
    assert not tr&va
    for s,d in [('train',trainset),('valid',valid)]:
        info[s+'_manifest']=(args.cache/(s+'.ready')).read_text()
        write_csv(out/(s+'_clips.csv'),[dict(clip=k,n=n,V=y[0],A=y[1]) for k,n,y in zip(d.keys,d.counts,d.truth)])
    (out/'run.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    shutil.copyfile(args.config,out/'config.yml')
    def images(s,d):
        x=np.load(args.cache/(s+'.npy'),mmap_mode='c')
        assert x.shape==(len(d.y),aug.size,aug.size)
        return torch.from_numpy(x).to(device)
    valid_x=images('valid',valid)
    if not args.eval:
        train_x=images('train',trainset)
        train_y=torch.from_numpy(trainset.y).to(device)
    predictions={'Mean':np.broadcast_to(trainset.y.mean(0,dtype=float).astype('float32'),valid.y.shape).copy()}
    for name,params in cfg['experiments'].items():
        if args.eval:
            net=CNNNet(pretrain_weight=args.eval/(name+'.pt')).to(device,memory_format=torch.channels_last)
            predictions[name]=predict(net,valid_x,center,cfg['train']['batch'])
        else:
            predictions[name]=train(name,params,cfg,train_x,train_y,valid_x,valid,out,aug,center)
    data=[SimpleNamespace(idx=idx,valence=v,arousal=a) for idx,(v,a) in zip(valid.ids,valid.y)]
    course=Accuracy(data)
    results=[]
    for name,pred in predictions.items():
        r=evaluate(name,valid,pred)
        results.extend(r)
        if name!='Mean':
            print(name)
            ref=course.by_frames(pred)+course.by_clips(pred)
            np.testing.assert_allclose(ref,[t['percent'] for t in r],atol=1e-6)
    write_csv(out/'metrics.csv',results)
    for level,keys,truth in [('frame',valid.frames,valid.y),('clip',valid.keys,valid.truth)]:
        pp={m:(p if level=='frame' else clips(valid,p)) for m,p in predictions.items()}
        write_csv(out/(level+'_predictions.csv'),[dict(key=k,V=t[0],A=t[1],
                  **{m+'_'+a:p[i,j] for m,p in pp.items() for j,a in enumerate('VA')})
                  for i,(k,t) in enumerate(zip(keys,truth))])
    print('Finished',out,flush=True)


if __name__=='__main__':
    main()

