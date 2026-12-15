"""Matched counterfactual advantage learning relative to the frozen parent's suggested action."""
import argparse,os,time
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from banks_delay import HERE,save
from train_delay import loadset,get
from pair_model import PairNet
from value_model import torch,ValueNet
def embeddings(tab,dev,arm):
    ps=[]
    for scale in ('small','large'):
        m=ValueNet().to(dev).eval().requires_grad_(False);m.load_state_dict(torch.load(HERE/(scale+'-'+arm+'.pt'),map_location='cpu',weights_only=True)['state']);zs=[]
        with torch.inference_mode():
            for i in range(0,len(tab['y']),768):
                xs,_=get(tab,slice(i,i+768),dev);zs.append(m(*xs).cpu().numpy().astype(np.float16))
        ps.append(np.concatenate(zs))
    return ps
def main():
    ap=argparse.ArgumentParser();ap.add_argument('size',type=int);ap.add_argument('--steps',type=int,default=2400);ap.add_argument('--batch',type=int,default=384);ap.add_argument('--mixed',type=int,default=0);a=ap.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    old=[HERE/'encoded'/f'w9-{i:03}.npz' for i in range(15)];extra=[HERE/'pair-encoded'/f'{j:03}-{k}.npz' for j in range(a.size//100) for k in range(4)];files=old+extra
    if a.mixed:files.extend(HERE/'extra-encoded'/f'new-{j:03}.npz' for j in range(a.mixed//100))
    prefix=f'pair{a.size}' if not a.mixed else f'pair-m{a.mixed}-w{a.size}'
    while not all(f.is_file() for f in files):time.sleep(3)
    tab,n=loadset(files);dev='cuda' if torch.cuda.is_available() else 'cpu';pres=[embeddings(tab,dev,arm) for arm in ('zero','dense')]
    y=tab['y'];legal=tab['a'][:,:,0]>100;m=tab['m'];b=m[:,8];ids=np.arange(len(y));base=y[ids,b];gain=(base&1)==0;gain&=((y&1)>0).any(1)
    loss=(base&1)>0;loss&=((~y&1).astype(bool)&legal).any(1);margin=((y&~base[:,None])!=0).any(1);allrows=np.arange(len(y));sets=[allrows,np.flatnonzero(gain),np.flatnonzero(loss),np.flatnonzero(margin),np.flatnonzero((m[:,13]>0)|gain)]
    bs=np.asarray([.29,.18,.25,.19,.09])*a.batch;bs=bs.astype(int);bs[0]+=a.batch-bs.sum();rng=np.random.default_rng(981732);torch.manual_seed(32815);models=[PairNet(.15 if a.mixed else 0).to(dev) for _ in range(2)];models[1].load_state_dict(models[0].state_dict());opts=[torch.optim.AdamW(net.parameters(),lr=.00062,weight_decay=.001) for net in models]
    start=time.monotonic();history=[]
    for step in range(a.steps):
        idx=np.concatenate([rng.choice(g,len_ ) for g,len_ in zip(sets,bs)]);xs,yy=get(tab,idx,dev);basis=torch.as_tensor(b[idx].astype(np.int64),device=dev);targets=(yy[:,:,None]>>torch.arange(11,device=dev))&1;labels=1+targets-targets[torch.arange(len(idx),device=dev),basis][:,None];mask=xs[3][:,:,0]>100;mask[torch.arange(len(idx),device=dev),basis]=False;logs=[]
        for j,(net,opt) in enumerate(zip(models,opts)):
            if a.mixed:torch.manual_seed(475030+step)
            for g in opt.param_groups:g['lr']=.00062*(.2+.8*(1+np.cos(np.pi*step/a.steps))/2)
            before=[torch.as_tensor(z[idx],device=dev) for z in pres[j]];ll=net(*xs,*before,basis);ts=(labels if j else labels[:,:,:1].expand_as(labels)).long();w=ll.new_tensor([1.4,.55,1.65])[ts];w=w*mask[:,:,None]*ll.new_tensor([2.2,1,1,1,1,1,1,1,1,1,1]);lossval=-(ll.log_softmax(-1).gather(-1,ts[:,:,:,None]).squeeze(-1)*w).sum()/w.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);lossval.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step()
            if step%400==0:logs.append(round(float(lossval.detach()),5))
        if step%400==0:history.append([step,*logs]);print(a.size,step,logs,flush=True)
    for net,arm in zip(models,('zero','dense')):torch.save(dict(state=net.cpu().state_dict(),size=a.size,arm=arm,steps=a.steps),HERE/f'{prefix}-{arm}.pt')
    save(HERE/(f'pair-fit-{a.size}.json' if not a.mixed else prefix+'-fit.json'),dict(geometries=n,extra_actual_wave9=a.size,extra_counterfactual=a.mixed,steps=a.steps,batch=a.batch,rows=len(y),groups=list(map(len,sets)),history=history,seconds=round(time.monotonic()-start),files=[f.name for f in files]))
if __name__=='__main__':main()
