"""Matched extra fit on mistakes, ambiguous low-fuel decisions and corresponding successes."""
import numpy as np
from banks import HERE,save,digest
from training import torch,F,load,clusters,tables,forward,per_action,SEED
from hard_model import HardExperts
def main():
    files=sorted(p for p in (HERE/'encoded').glob('*.npz') if not p.name.startswith('pick-'));t=load(files);y=t['y'];m=t['meta'];f=t['fields'][:,36:].reshape(-1,8,24);valid=t['valid'];eligible=np.flatnonzero(~valid);pseudo,stats=clusters(t['fields'],valid);t['pseudo']=pseudo;device='cuda' if torch.cuda.is_available() else 'cpu';gpu=tables(t,device);torch.manual_seed(891132720);rng=np.random.default_rng(891132720)
    init=HardExperts().state_dict();nets=[];opts=[];pr=t['prior'].astype(np.float32);pr=np.exp(pr-pr.max(2,keepdims=True));prob=pr[:,:,0]/pr.sum(2);rank=np.where(y!=3,prob,-2);candidate=rank.argmax(1);wrong=y[np.arange(len(y)),candidate]!=0;ambig=np.sort(rank,axis=1)[:,-1]-np.sort(rank,axis=1)[:,-2]<.36
    unknown=~(f[:,:,21]>100).any(1);early=m[:,0]<15;critical=(m[:,2]>=m[:,4])&(m[:,2]-m[:,4]<=5);recorded=m[:,14]>0;error=recorded&(y[np.arange(len(y)),m[:,8].clip(0,7)]!=0);h4=t['tier']==4
    weight=1.+2.*unknown+5.*wrong+2.*ambig+3.*(unknown&early)+5.*(critical&unknown)+8.*(critical&error)+19.*(critical&error&h4)+15.*(critical&recorded&~error&unknown)+65.*m[:,13]+3.*(m[:,14]==2);p=weight[eligible]/weight[eligible].sum();history=[]
    for n in ('ordinary','family'):
        net=HardExperts().to(device);net.load_state_dict(init);net.load_state_dict(torch.load(HERE/(n+'.pt'),map_location=device,weights_only=True)['state'],strict=False);nets.append(net);opts.append(torch.optim.AdamW(net.parameters(),lr=.00042,weight_decay=.018))
    for ep in range(9):
        if ep in (4,7):
            for op in opts:
                for group in op.param_groups:group['lr']*=.53
        draw=rng.choice(eligible,240*768,replace=True,p=p);losses=[0.,0.]
        for offset in range(0,len(draw),768):
            ii=torch.as_tensor(draw[offset:offset+768],device=device);yy=gpu['y'][ii].long()
            for j,(net,op) in enumerate(zip(nets,opts)):
                mix,head,router=forward(net,gpu,ii);target=gpu['fam' if j else 'pseudo'][ii].long();chosen=head[torch.arange(len(ii),device=device),:,target,:].log_softmax(-1);loss=per_action(mix,yy).mean()+.70*per_action(chosen,yy).mean()+.30*F.cross_entropy(router,target);op.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);op.step();losses[j]+=float(loss.detach())
        history.append([q/240 for q in losses]);print('hard',ep+1,history[-1],flush=True)
    for n,q in zip(('ordinary','family'),nets):torch.save(dict(state={k:v.detach().cpu() for k,v in q.state_dict().items()},architecture='private-hard-v1'),HERE/('hard-'+n+'.pt'))
    save(HERE/'hard-fit.json',dict(seed=891132720,head_train=int(len(eligible)),distinct_train=int(len(set(t['idx'][eligible]))),epochs=9,steps_per_epoch=240,batch=768,parameters=sum(v.numel() for v in nets[0].parameters()),initial_parent=[digest(HERE/(k+'.pt')) for k in ('ordinary','family')],same_initial_private=True,same_draw=True,history=history,hard_source_only=True))
if __name__=='__main__':main()
