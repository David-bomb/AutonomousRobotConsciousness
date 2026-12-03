"""Equal optimizer updates and examples for two heads at two geometry budgets."""
import argparse,time,os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from banks_delay import HERE,save
from value_model import ValueNet,torch
import numpy as np
from torch.nn.functional import binary_cross_entropy_with_logits,softplus
KEYS=('z','p','g','a','y','m','geo','tier')
def loadset(paths):
    vals={k:[] for k in KEYS};n=0
    for f in paths:
        with np.load(f) as tab:
            for k in KEYS:
                arr=tab[k];vals[k].append(arr.astype(np.int32)+n if k=='geo' else arr)
            n+=len(tab['geometry'])
    return {k:np.concatenate(v) for k,v in vals.items()},n
def paths(scale):
    root=HERE/'encoded';return [root/f'w9-{i:03}.npz' for i in range(15)]+[root/f'train-{i:03}.npz' for i in range(20 if scale=='small' else 160)]
def select(d):
    m=d['m'];yb=d['y'];lg=d['a'][:,:,0]>100;positive=(yb&1)>0;diff0=positive.any(1)&(positive!=lg).any(1)
    mx=yb.max(1);mn=np.where(lg,yb,65535).min(1);margin=(mx!=mn)&(mx>0);critical=m[:,13]>0;early=(m[:,10]+m[:,11])==0;wide=(m[:,2]-m[:,4])>8
    return [np.arange(len(m)),np.flatnonzero(diff0),np.flatnonzero(margin),np.flatnonzero(critical|diff0&(early&wide)),np.flatnonzero(margin&~early)]
def get(d,idx,device):
    return [torch.as_tensor(d[k][idx],device=device) for k in KEYS[:4]],torch.as_tensor(d['y'][idx].astype(np.int32),device=device)
def objective(logits,y,leg,curve):
    shifts=torch.arange(11,device=logits.device);t=((y[:,:,None]>>shifts)&1).float()
    if not curve:t=t[:,:,:1].expand_as(t)
    legal=leg[:,:,None];kp=logits.new_tensor([2.5,1,1,1,1,1,1,1,1,1,1]);n=leg.sum(1).clamp_min(1)
    b=binary_cross_entropy_with_logits(logits,t,reduction='none');b=((b*legal).sum(1)/n[:,None]*kp).mean()
    pos=t*legal;neg=(1-t)*legal;np_=pos.sum(1);nn=neg.sum(1);has=(np_>0)&(nn>0);gap=(logits*pos).sum(1)/np_.clamp_min(1)-(logits*neg).sum(1)/nn.clamp_min(1)
    rank=(softplus(1-gap)*has*kp).sum()/(has*kp).sum().clamp_min(1);return b+.7*rank
def train(scale,steps,batch):
    files=paths(scale)
    while any(not p.is_file() for p in files):time.sleep(2)
    d,geoms=loadset(files);groups=select(d);dev='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    rng=np.random.default_rng(274918);torch.manual_seed(7341);nets=[ValueNet().to(dev) for _ in range(2)];nets[1].load_state_dict(nets[0].state_dict());opts=[torch.optim.AdamW(n.parameters(),lr=.0008,weight_decay=.00015) for n in nets]
    sizes=np.array([.27,.24,.22,.11,.16])*batch;sizes=sizes.astype(int);sizes[0]+=batch-sizes.sum();hist=[];start=time.monotonic()
    if (HERE/f'train-{scale}.json').exists():return
    for step in range(steps):
        ids=np.concatenate([rng.choice(g if len(g) else groups[0],n) for n,g in zip(sizes,groups)]);xs,y=get(d,ids,dev);legal=xs[3][:,:,0]>100;ls=[]
        for j,(net,opt) in enumerate(zip(nets,opts)):
            for g in opt.param_groups:g['lr']=.0008*(.25+.75*(1+np.cos(np.pi*step/steps))/2)
            loss=objective(net(*xs),y,legal,j==1);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            if step%500==0:ls.append(round(float(loss.detach()),5))
        if step%500==0:hist.append([step,*ls]);print(scale,step,ls,round(time.monotonic()-start),flush=True)
    for n,net in zip(['zero','dense'],nets):torch.save(dict(state=net.cpu().state_dict(),scale=scale,target=n,steps=steps),HERE/f'{scale}-{n}.pt')
    save(HERE/f'train-{scale}.json',dict(scale=scale,train_geometries=geoms,physical_rows=len(d['y']),groups=list(map(len,groups)),steps=steps,batch=batch,seed=274918,torch_seed=7341,elapsed_seconds=round(time.monotonic()-start,2),loss_history=hist,files=[p.name for p in files]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=4200);p.add_argument('--batch',type=int,default=512);a=p.parse_args()
    for scale in ('small','large'):train(scale,a.steps,a.batch)
