"""Compute the frozen spatial representation once for both matched students."""
import argparse,os,zipfile
from pathlib import Path
for s in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[s]='1'
from banks import HERE
from encoder import np,WIDTH,SP
from model import torch,Spatial
torch.set_num_threads(1)
def main():
    a=argparse.ArgumentParser();a.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');args=a.parse_args();d=HERE/'encoded';d.mkdir(exist_ok=True);net=Spatial();net.load_state_dict(torch.load(HERE/'spatial-init.pt',map_location='cpu',weights_only=True));net.to(args.device).eval().requires_grad_(False)
    for f in sorted((HERE/'data').glob('*.npz')):
        out=d/f.name
        if out.exists():continue
        try:pack=np.load(f);x=pack['x']
        except (OSError,ValueError,zipfile.BadZipFile):continue
        z=[];pr=[]
        with torch.no_grad():
            for k in range(0,len(x),512):
                h,p=net.latent(torch.as_tensor(x[k:k+512,:SP],device=args.device));z.append(h.cpu().numpy().astype(np.float16));pr.append(p.cpu().numpy().astype(np.float16))
        tmp=out.with_suffix('.partial')
        with tmp.open('wb') as ff:np.savez_compressed(ff,latent=np.concatenate(z),prior=np.concatenate(pr),fields=x[:,SP:WIDTH],y=x[:,WIDTH:],**{n:pack[n] for n in ['meta','idx','fam','tier','valid']})
        tmp.replace(out);pack.close()
        print('encoded',out.name,len(x),flush=True)
if __name__=='__main__':main()
