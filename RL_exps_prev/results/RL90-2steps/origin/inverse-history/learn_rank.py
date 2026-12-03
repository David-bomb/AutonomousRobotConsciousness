"""Train and evaluate the inverse origin ranking head on disjoint episodes."""
from collections import Counter
import json
from banks import HERE,bank,save
from collect import environment
from history import evidence,route_features
from runtime_local import MOVES,previous,np,torch
from rank import candidate_features,Rank,ranked
from torch.nn import functional as F
def stream(split):
    rows={r["geometry"]:r for r in bank(split)}
    for line in (HERE/(split+"-prefixes.jsonl")).read_bytes().splitlines():
        rec=json.loads(line);r=rows[rec["geometry"]];e=environment(r);h=(None,None);start=e.position[0]+e.position[1]*len(e.view.memory[0])
        take=dict(rec["labels"])
        for n,a in enumerate(rec["seq"]):
            v=e.view
            if n in take:
                ev=evidence(v,h)
                if ev is not None:yield r["geometry"],v,ev,start,n
            h=previous(v);e.step(MOVES[a])
def fit():
    records=[];labels=[]
    for g,v,ev,start,n in stream("fit"):
        c=ev[0];ii=np.flatnonzero(c[:,0]==start)
        if len(ii):records.append(candidate_features(v,ev));labels.append(ii[0])
    dim=records[0].shape[1];width=max(map(len,records));x=np.zeros((len(records),width,dim),np.float32);mask=np.zeros(x.shape[:2],bool)
    for i,r in enumerate(records):x[i,:len(r)]=r;mask[i,:len(r)]=True
    xx=torch.from_numpy(x);mm=torch.from_numpy(mask);yy=torch.tensor(labels)
    torch.manual_seed(918271);model=Rank(dim);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.008);rng=np.random.default_rng(918271)
    for ep in range(20):
        if ep==12:
            for gg in opt.param_groups:gg["lr"]*=.3
        for ix in np.array_split(rng.permutation(len(records)),max(1,len(records)//100)):
            logits=model(xx[ix]).masked_fill(~mm[ix],-1e4)
            loss=F.cross_entropy(logits,yy[ix]);opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(size=dim,weights=model.state_dict()),HERE/"origin-rank.pt")
def enrich(split):
    raw=np.load(HERE/(split+"-features.npz"));base=raw["none"];xs=[];cnt=Counter()
    for g,v,ev,start,n in stream(split):
        qq=ranked(v,ev);pp=qq.sum((1,2));tt=qq.sum((0,2));c=ev[0];p=int(c[pp.argmax(),0]);t=int(tt.argmax())
        w=len(v.memory[0]);cnt.update(n=1,origin_exact=p==start,t_exact=t==n,
          xy_abs=max(abs(p%w-start%w),abs(p//w-start//w)),t_abs=abs(t-n))
        i=len(xs);assert n==raw["steps"][i]
        xs.append(np.concatenate([base[i],route_features(v,ev,"rank")],axis=1))
    assert len(xs)==len(base)
    np.savez_compressed(HERE/(split+"-rank.npz"),rank=np.array(xs),labels=raw["labels"],mask=raw["mask"])
    save(HERE/(split+"-rank-audit.json"),dict(cnt));print(split,cnt,flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");a=p.parse_args()
    if not a.resume:fit()
    enrich("cal");enrich("fit")
    from learn import train
    train(np.load(HERE/"fit-rank.npz"),"rank",24)
