"""Task 6. From pytorch/AEmotionNet run python main.py --config=config.yml --host=server."""
import argparse,json,platform,shutil,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch,yaml
from prepare import prepare,read,write,sha
from models.stp_net import STPNet
from accuracy import Accuracy3D
from pytorch.common.losses import TotalLoss


def load(cache,split,device,stats=None):
    rows=read(cache/(split+'.csv'))
    arr=np.load(cache/(split+'.npy'),mmap_mode='r')
    if stats is None:
        stats=(arr.mean(0,dtype='float64').astype('f'),arr.std(0,dtype='float64').astype('f').clip(min=.0001))
    mu,sigma=stats
    norm=(arr-mu)/sigma
    lengths=np.array([int(r['T']) for r in rows])
    assert norm.shape==(sum(lengths),80) and min(lengths)>0 and np.isfinite(norm).all()
    y=np.array([[r['arousal'],r['valence']] for r in rows],dtype='f')
    return SimpleNamespace(rows=rows,x=torch.from_numpy(norm).to(device),lengths=lengths,
        first=lengths.cumsum()-lengths,y=y,yt=torch.from_numpy(y).to(device),stats=stats)


def groups(data,bs,rng=None):
    ids=np.argsort(data.lengths,kind='stable')
    if rng is not None:
        ids=np.concatenate([rng.permutation(ids[i:i+bs*6]) for i in range(0,len(ids),bs*6)])
    # Nearly equal groups avoid a tiny last batch for the CCC term.
    chunks=np.array_split(ids,(len(ids)+bs-1)//bs)
    if rng is not None:rng.shuffle(chunks)
    return chunks


def batch(d,ix,extra=0):
    dev=d.x.device
    lens=d.lengths[ix]
    t=int((max(lens)+31)//32*32)+extra
    offsets=torch.as_tensor(d.first[ix],device=dev)
    size=torch.as_tensor(lens,device=dev)
    p=torch.arange(t,device=dev)[None,:]
    idx=offsets[:,None]+torch.minimum(p,size[:,None]-1)
    x=d.x.index_select(0,idx.flatten()).reshape(len(ix),t,80)
    return x.masked_fill((p>=size[:,None]).unsqueeze(-1),0).transpose(1,2).contiguous(),size


@torch.inference_mode()
def predict(net,data,bs):
    net.eval()
    pred=torch.empty_like(data.yt)
    for ix in groups(data,bs):
        pred[torch.as_tensor(ix,device=pred.device)]=net(*batch(data,ix))
    return pred.cpu().numpy()


def metrics(y,z):
    rows=[]
    for j,axis in enumerate(('arousal','valence')):
        a,b=y[:,j].astype(float),z[:,j].astype(float)
        ccc=2*np.mean((a-a.mean())*(b-b.mean()))/(a.var()+b.var()+(a.mean()-b.mean())**2)
        err=abs(a-b)
        hits=int((np.abs(y[:,j]-z[:,j])<.1).sum())
        rows.append(dict(axis=axis,CCC=ccc,MAE=err.mean(),RMSE=np.mean(err**2)**.5,
                         hits=hits,percent=100*hits/len(a)))
    return rows


def run(cfg,train,valid,out,weights,mode,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    tc=cfg['train'];bs=cfg['train_batcher']['batch']
    name=f'{mode}_{seed}'
    device=valid.x.device
    net=STPNet(cfg['net']['softmax_size'],cfg['net']['depth'],mode).to(device)
    print(name,sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    history=[]
    if weights:
        net.load_state_dict(torch.load(weights/(name+'.pt'),map_location=device,weights_only=True))
        z=predict(net,valid,bs)
    else:
        loss=TotalLoss(cfg['losses'])
        opt=torch.optim.AdamW(net.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,tc['epochs'])
        for ep in range(1,tc['epochs']+1):
            start=time.perf_counter()
            net.train()
            total=torch.zeros((),device=device)
            order=groups(train,bs,rng)
            assert np.array_equal(np.sort(np.concatenate(order)),np.arange(len(train.y)))
            for ix in order:
                x,n=batch(train,ix)
                y=train.yt[torch.as_tensor(ix,device=device)]
                opt.zero_grad(set_to_none=True)
                pred=net(x,n)
                cost=loss(pred,y)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                opt.step()
                total+=cost.detach()*len(ix)
            avg=total.item()/len(train.y)
            z=predict(net,valid,bs)
            assert np.isfinite(avg) and np.isfinite(z).all()
            a,v=metrics(valid.y,z)
            score=(a['CCC']+v['CCC'])/2
            history.append(dict(mode=mode,seed=seed,epoch=ep,lr=opt.param_groups[0]['lr'],
                    train_loss=avg,valid_loss=loss(torch.from_numpy(z),torch.from_numpy(valid.y)).item(),
                    arousal_CCC=a['CCC'],valence_CCC=v['CCC'],mean_CCC=score,seconds=time.perf_counter()-start))
            scheduler.step()
            print(name,ep,round(avg,5),round(score,5),round(history[-1]['seconds'],3),flush=True)
        torch.save(net.state_dict(),out/(name+'.pt'))
    report=metrics(valid.y,z)
    original=Accuracy3D(valid.rows).by_clips(valid.y,z)
    np.testing.assert_allclose(original,[r['percent'] for r in report],atol=1e-6)
    for r in report:r.update(mode=mode,seed=seed)
    predictions=[dict(mode=mode,seed=seed,clip=r['clip'],arousal=y[0],valence=y[1],
                      pred_arousal=p[0],pred_valence=p[1]) for r,y,p in zip(valid.rows,valid.y,z)]
    return history,report,predictions


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='config.yml')
    parser.add_argument('--host',default='server')
    parser.add_argument('--data',type=Path)
    parser.add_argument('--cache',type=Path,default=Path('cache'))
    parser.add_argument('--out',type=Path,default=Path('repeat'))
    parser.add_argument('--eval',type=Path)
    parser.add_argument('--one',action='store_true',help='Only the required mean and variance model with the first seed')
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    root=args.data or Path(cfg['dataset'][args.host])
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise FileExistsError('Choose an empty --out')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    info=dict(device=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU',
              python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)
    shutil.copyfile(args.config,out/'config.yml')
    for s in ('train','valid'):
        prepare(root,args.cache,cfg,s)
        info[s+'_sha256']=sha(args.cache/(s+'.npy'))
        shutil.copyfile(args.cache/(s+'.csv'),out/(s+'.csv'))
    if args.eval:
        saved=np.load(args.eval/'norm.npz')
        stats=saved['mean'],saved['std']
        train=None
    else:
        train=load(args.cache,'train',device)
        stats=train.stats
        np.savez(out/'norm.npz',mean=stats[0],std=stats[1])
    valid=load(args.cache,'valid',device,stats)
    tr,va=[read(out/(s+'.csv')) for s in ('train','valid')]
    for key in ('clip','wav_sha256'):
        assert not {r[key] for r in tr}&{r[key] for r in va}
    info.update(train_clips=len(tr),valid_clips=len(va))
    print(info,flush=True)
    history=[];scores=[];pred=[]
    modes=[cfg['net']['pooling']] if args.one else cfg['train']['modes']
    seeds=cfg['train']['seeds'][:1] if args.one else cfg['train']['seeds']
    for mode in modes:
        for seed in seeds:
            h,m,p=run(cfg,train,valid,out,args.eval,mode,seed)
            history.extend(h); scores.extend(m);pred.extend(p)
            if history:write(out/'history.csv',history)
            write(out/'metrics.csv',scores)
            write(out/'predictions.csv',pred)
    info['peak_MiB']=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0
    (out/'run.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print('Completed',info,flush=True)


if __name__=='__main__':
    main()

