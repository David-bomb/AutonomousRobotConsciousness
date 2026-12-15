"""Независимое восстановление первого подготовительного batch и результата на CPU."""
import numpy as np
from audit85 import BR,HERE,write,get,rows,sha
import sys
sys.path.insert(0,str(BR))
from addressed85 import Sequence
import torch

def main():
    allrows=[(BR/"runs"/stage,r) for stage in ("AP01p","AP01t")
             for r in rows(BR/"runs"/stage/"index.jsonl") if r["role"]=="fit"]
    assert len(allrows)==4000
    bounds=np.r_[0,np.cumsum([r["positions"] for _,r in allrows])]
    qbounds=np.r_[0,np.cumsum([r["queries"] for _,r in allrows])]
    rng=np.random.default_rng(85003)
    imap=rng.integers(len(allrows),size=128)
    iobs=rng.integers(bounds[imap],bounds[imap+1])-bounds[imap]
    records={};low=[];high=[]
    for i,j in zip(imap,iobs):
        if i not in records:
            folder,r=allrows[i]
            p=folder/r["file"];assert sha(p)==r["sha"]
            with np.load(p) as data:
                records[i]={name:data[name] for name in data.files}
        match=np.flatnonzero(records[i]["slot"]==j)
        low.append(qbounds[i]+match[0]);high.append(qbounds[i]+match[-1]+1)
    qids=rng.integers(low,high)-qbounds[imap]
    def gather(key,at):
        return torch.from_numpy(np.stack([records[i][key][j] for i,j in zip(imap,at)]))
    inputs=[gather(k,iobs) for k in ("local","overview","scalar")]+[gather("target",qids)]
    moves=gather("moves",qids).long();leg=gather("legal",iobs)
    def forward(net):
        mixture,step=net(*inputs)
        log=mixture.log_softmax(1)
        for t in range(moves.shape[1]):
            a=moves[:,t]
            ix=a.clamp(min=0)[:,None,None].expand(-1,4,1)
            log=log+step[:,:,t,:].log_softmax(2).gather(2,ix).squeeze(2)*(a>=0)[:,None]
        cost=-(log.logsumexp(1)/(moves>=0).sum(1)).mean()
        first=(mixture.softmax(1).unsqueeze(2)*step[:,:,0,:].softmax(2)).sum(1)*leg
        return cost,first/first.sum(1,keepdim=True)
    torch.set_num_threads(1);torch.manual_seed(85002)
    model=Sequence()
    cost,first=forward(model);cost.backward()
    grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2))
    state=torch.load(BR/"runs/AP02p/resume.pt",map_location="cpu",weights_only=True)
    delta=max(float((v-state["model"][k]).abs().max()) for k,v in model.state_dict().items())
    model.load_state_dict(state["model"])
    with torch.inference_mode():
        _,post=forward(model)
    dp=float((post-first.detach()).abs().max())
    reported=get(BR/"runs/AP02p/result.json")
    data=dict(loss=float(cost.detach()),grad=grad,weights=delta,physical=dp)
    error={k:abs(v-reported[k]) for k,v in data.items()}
    write(HERE/"AV04b-pilot.json",dict(recovered=data,error=error,examples=128,
                                       unique_maps=len(set(imap)),checkpoint_sha256=sha(BR/"runs/AP02p/resume.pt")))
    assert max(error.values())<2e-5
    print(data,error)
if __name__=="__main__":
    main()

