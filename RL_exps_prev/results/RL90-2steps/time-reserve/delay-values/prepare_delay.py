"""Stream the same spatial features for the control and delay-curve students."""
import os,time
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from banks_delay import HERE
from value_model import unpack,torch
import numpy as np
def main():
    torch.set_num_threads(1);dev='cuda' if torch.cuda.is_available() else 'cpu';dst=HERE/'encoded';dst.mkdir(exist_ok=True);n=0
    while True:
        paths=sorted((HERE/'data').glob('*.npz'),key=lambda p:(0 if p.stem.startswith('w9') else 1 if p.stem.startswith('valid') else 2,p.name))
        for f in paths:
            out=dst/f.name
            if out.exists():continue
            with np.load(f) as data:
                x=data['x'];tab=[[] for _ in range(4)]
                with torch.inference_mode():
                    for k in range(0,len(x),384):
                        vals=unpack(torch.as_tensor(x[k:k+384],device=dev),dev)
                        for j,v in enumerate(vals):tab[j].append(v.cpu().numpy().astype(np.float16 if j<2 else np.uint8,copy=False))
                tmp=out.with_suffix('.partial')
                with tmp.open('wb') as ff:np.savez(ff,**{k:np.concatenate(mm) for k,mm in zip(('z','p','g','a'),tab)},**{k:data[k] for k in ('y','m','tier','geo','geometry')})
                os.replace(tmp,out);n+=1
                if n%10==0:print('encoded',n,out.name,flush=True)
        if len(paths)>=188 and all((dst/f.name).exists() for f in paths):return
        time.sleep(2)
if __name__=='__main__':main()
