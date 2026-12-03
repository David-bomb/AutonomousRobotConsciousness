"""Matched four-expert likelihood objectives with supervised or observable-only expert assignments."""
import argparse,copy,json,os
from collections import Counter
for s in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[s]='1'
from banks import HERE,save,digest
from encoder import np,G,A
from model import torch,Experts,F
torch.set_num_threads(1)
SEED=89113701
def load(files):
    tables={}
    for p in files:
        with np.load(p) as z:
            for k in z.files:tables.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in tables.items()}
def clusters(x,valid):
    # The control's auxiliary targets are assigned with only visible morphology.
    # Initial centers and four equal-capacity output branches are shared protocol choices.
    x=x[:,:22].astype(np.float32)-100;tr=np.flatnonzero(~valid);rng=np.random.default_rng(SEED);ii=rng.choice(tr,min(45000,len(tr)),False);z=x[ii];mean=z.mean(0);scale=z.std(0).clip(2);z=(z-mean)/scale
    centers=z[rng.choice(len(z),4,False)].copy()
    for k in range(22):
        m=((z[:,None]-centers[None])**2).mean(2).argmin(1);centers=np.stack([z[m==i].mean(0) if (m==i).any() else centers[i] for i in range(4)])
    assignment=[]
    for z0 in np.array_split(x,max(1,len(x)//16000)):
        assignment.extend(((((z0-mean)/scale)[:,None]-centers[None])**2).mean(2).argmin(1))
    return np.array(assignment),dict(mean=mean.tolist(),scale=scale.tolist(),centers=centers.tolist())
def tables(t,device):
    out={k:torch.as_tensor(v,device=device) for k,v in t.items() if k in ('latent','prior','fields','y','fam','pseudo')};return out
def forward(net,t,i):
    f=t['fields'][i];return net(t['latent'][i],t['prior'][i],f[:,:G],f[:,G:].reshape(-1,8,A))
def per_action(logp,y):
    legal=y!=3;true=y.clamp_max(2);ce=-logp.gather(-1,true[:,:,None]).squeeze(-1);ce=(ce*legal).sum(1)/legal.sum(1).clamp_min(1)
    score=logp[:,:,0].masked_fill(~legal,-1e4);good=y==0;rank=torch.logsumexp(score*2,1)-torch.logsumexp((score*2).masked_fill(~good,-1e4),1)
    return ce+.40*rank
def train(t,files,epochs=14,batch=1024):
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);rng=np.random.default_rng(SEED);x=t['fields'];m=t['meta'];y=t['y'];idtr=np.flatnonzero(~t['valid']);valid=np.flatnonzero(t['valid']);assert not set(t['idx'][idtr]).intersection(t['idx'][valid]);assert np.all((y==0).any(1))
    pseudo,stats=clusters(x,t['valid']);t['pseudo']=pseudo;gpu=tables(t,device);initial=Experts().state_dict();nets=[];opts=[]
    for j in range(2):
        model=Experts().to(device);model.load_state_dict(initial);nets.append(model);opts.append(torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.018))
    gap=m[:,2]-m[:,4];critical=(gap>=0)&(gap<=5);parent=m[:,8].clip(0,7);error=(m[:,14]>0)&(y[np.arange(len(y)),parent]!=0);last=m[:,13].astype(bool)
    weight=1.+.55*(t['tier']==4)+1.4*critical+.65*(m[:,9]>=3)+1.5*(critical&error)+4.5*last+.5*(m[:,14]==2)
    steps=max(25,int(np.ceil(len(idtr)/batch)));p=weight[idtr]/weight[idtr].sum();history=[]
    for ep in range(epochs):
        if ep in (epochs//2,epochs-3):
            for op in opts:
                for group in op.param_groups:group['lr']*=.48
        for net in nets:net.train()
        draw=rng.choice(idtr,steps*batch,replace=True,p=p);err=[0.,0.]
        for offset in range(0,len(draw),batch):
            ii=torch.as_tensor(draw[offset:offset+batch],device=device);yy=gpu['y'][ii].long()
            for j,(model,op) in enumerate(zip(nets,opts)):
                mix,head,router=forward(model,gpu,ii);target=gpu['fam' if j else 'pseudo'][ii].long();selected=head[torch.arange(len(ii),device=device),:,target,:].log_softmax(-1)
                loss=per_action(mix,yy).mean()+.70*per_action(selected,yy).mean()+.30*F.cross_entropy(router,target);op.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);op.step();err[j]+=float(loss.detach())
        row=dict(epoch=ep+1,training=[n/steps for n in err]);history.append(row);print('epoch',row,flush=True)
    for name,net in zip(('ordinary','family'),nets):torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},architecture='frozen-spatial+four-experts-v1'),HERE/(name+'.pt'))
    save(HERE/'fit.json',dict(seed=SEED,device=device,epochs=epochs,batch=batch,steps=steps,examples=len(y),train=len(idtr),valid=len(valid),train_geometries=len(set(t['idx'][idtr])),valid_geometries=len(set(t['idx'][valid])),same_init=True,same_draw=True,parameters=sum(p.numel() for p in nets[0].parameters()),pseudo=stats,history=history,sources=[q.name for q in files],frozen_spatial=digest(HERE/'spatial-init.pt')))
def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=14);p.add_argument('--batch',type=int,default=1024);a=p.parse_args();files=sorted(f for f in (HERE/'encoded').glob('*.npz') if not f.name.startswith('pick-'));train(load(files),files,a.epochs,a.batch)
if __name__=='__main__':main()
