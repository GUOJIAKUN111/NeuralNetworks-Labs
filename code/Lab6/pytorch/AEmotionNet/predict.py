"""Run a trained STPNet on a directory of mono PCM16 WAVs or one WAV."""
from main import argparse,Path,torch,np,yaml,STPNet,write
from pytorch.common.audio_processor import AudioProcessor


@torch.inference_mode()
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('wav',type=Path)
    parser.add_argument('--weights',type=Path,default=Path('../../results'))
    parser.add_argument('--mode',choices=['mean_var','mean_std','mean'],default='mean_var')
    parser.add_argument('--seed',type=int,default=1234)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.out and args.out.exists():raise FileExistsError(args.out)
    cfg=yaml.safe_load((args.weights/'config.yml').read_text(encoding='utf8'))
    proc=AudioProcessor(**cfg['preproc']['audio'])
    norm=np.load(args.weights/'norm.npz')
    model=STPNet(pooling=args.mode)
    model.load_state_dict(torch.load(args.weights/f'{args.mode}_{args.seed}.pt',map_location='cpu',weights_only=True))
    model.eval()
    paths=sorted(args.wav.rglob('*.wav')) if args.wav.is_dir() else [args.wav]
    if not paths:raise ValueError('No WAV files found')
    rows=[]
    for p in paths:
        x,sr,n=proc.process(p)
        z=torch.from_numpy(((x-norm['mean'])/norm['std']).T.copy())[None]
        arousal,valence=model(z)[0].tolist()
        r=dict(file=str(p),seconds=n/sr,T=len(x),valence=valence,arousal=arousal)
        rows.append(r)
        if not args.out:print(r)
    if args.out:write(args.out,rows)


if __name__=='__main__':run()

