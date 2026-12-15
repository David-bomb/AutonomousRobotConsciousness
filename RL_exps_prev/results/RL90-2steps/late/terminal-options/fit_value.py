"""Form exact option labels along shared real paths and fit their binary terminal outcomes."""
import json
from collections import Counter
from banks import HERE,save
from common import np,torch,prefix,clone,advance,parent_action,Status
from trials import maps
from term_value import EXPERTS,option_inputs,ValueNet
from route_policy import region
from torch.nn import functional as F
def data():
    rows=[];targets=[];known=[];groups=[];steps=[]
    for name in ("pilot","reward-fit","advanced"):
        p=HERE/(name+".jsonl")
        if not p.exists():continue
        for line in p.read_bytes().splitlines():
            sample=json.loads(line);r=maps(sample["split"])[sample["index"]]
            seq=[None if k not in sample["runs"] else bytes.fromhex(sample["runs"][k]["actions"]) for k in EXPERTS]
            ends=[-1 if k not in sample["runs"] else int(sample["runs"][k]["outcome"]=="SUCCESS") for k in EXPERTS]
            e,h=prefix(r,bytes.fromhex(sample["prefix"]))
            def collect(e,h,t,idx):
                while len(idx)>=2 and e.status is Status.RUNNING:
                    if any(t>=len(seq[i]) for i in idx):break
                    choices={}
                    for i in idx:choices.setdefault(seq[i][t],[]).append(i)
                    v=e.view
                    if len(choices)>1 or (t==0 and len(set(ends[i] for i in idx))>1):
                        reg=region(v)
                        if reg is not None:
                            b=seq[0][t] if 0 in idx else parent_action(v,h);x,proposed=option_inputs(v,h,b)
                            assert all(proposed[i]==seq[i][t] for i in idx)
                            rows.append(x);targets.append([max(0,i) for i in ends]);known.append([i in idx for i in range(len(EXPERTS))])
                            groups.append(r["geometry"]);steps.append(e.steps)
                    if len(choices)>1:
                        for a,ii in choices.items():
                            if len(ii)>1:
                                c=clone(e);hh=advance(c,a);collect(c,hh,t+1,ii)
                        return
                    h=advance(e,next(iter(choices)));t+=1
            collect(e,h,0,[i for i,s in enumerate(seq) if s is not None])
    np.savez_compressed(HERE/"terminal-value-data.npz",x=np.asarray(rows),y=np.array(targets,np.float32),mask=np.array(known),
                        geometry=np.array(groups),step=np.array(steps))
def fit():
    d=np.load(HERE/"terminal-value-data.npz");x=torch.from_numpy(d["x"]);y=torch.from_numpy(d["y"]);mask=torch.from_numpy(d["mask"])
    ids=d["geometry"];maps=sorted(set(ids));rng=np.random.default_rng(79112873);rng.shuffle(maps)
    valid=np.isin(ids,maps[:max(8,len(maps)//6)]);mismatches=((y*mask).sum(1)>0)&(((1-y)*mask).sum(1)>0)
    torch.manual_seed(79112873);net=ValueNet(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02)
    train=np.flatnonzero(~valid);weights=torch.tensor([1/max(1,sum(ids==g))**.5 for g in ids],dtype=torch.float32)
    for ep in range(40):
        for ix in np.array_split(rng.permutation(train),max(1,len(train)//65)):
            z=net(x[ix]);mm=mask[ix];yy=y[ix]
            absolute=F.binary_cross_entropy_with_logits(z,yy,reduction="none")
            # Contrasting successes and failures from the very same physical state
            # identify the terminal effect of keeping an alternative route policy.
            comparisons=mm[:,:,None]&mm[:,None,:]&(yy[:,:,None]>yy[:,None,:])
            rank=F.softplus(-(z[:,:,None]-z[:,None,:]))
            loss=((absolute*mm).sum(1)/mm.sum(1)+2.5*(rank*comparisons).sum((1,2))/comparisons.sum((1,2)).clamp_min(1))
            loss=(loss*weights[ix]).sum()/weights[ix].sum();opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(dim=x.shape[-1],weights=net.state_dict()),HERE/"terminal-value.pt")
    with torch.no_grad():
        right=np.flatnonzero(valid);pred=net(x[right]).sigmoid();within=mask[right];brier=float(((pred-y[right])**2)[within].mean())
    save(HERE/"terminal-value-fit.json",dict(shared_states=len(x),terminal_labels=int(mask.sum()),mixed_states=int(mismatches.sum()),
        geometries=len(maps),hold_states=len(right),hold_brier=brier,seed=79112873))
    print("terminal value",len(x),int(mask.sum()),int(mismatches.sum()),brier,flush=True)
if __name__=="__main__":data();fit()
