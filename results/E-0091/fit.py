"""Fit two critics, an expectile value and the matched IQL/BC extraction."""
import copy
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from experiment import RUN,begin,device,get,lines,log,open_input,save,sha
from policy_impl import Actor,mlp

def expectile(diff):
    return torch.where(diff>=0,.7,.3)*diff.square()

def backup(reward,done,next_v):
    return reward+.99*(~done)*next_v

def stash(out,name,net,support,mode):
    path=out/(name+".pt")
    torch.save(dict(head={k:v.detach().cpu() for k,v in net.state_dict().items()},support=torch.as_tensor(support),mode=mode),path)
    return sha(path)

def parameter_digest(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def database(out):
    d=RUN/"EX-BUF"
    summary=get(open_input(out,d/"summary.json"))
    assert summary["admitted"]
    roster=sorted((r for r in lines(open_input(out,d/"decoded.jsonl")) if r["role"]=="fit"),key=lambda r:r["name"])
    fit=set(get(open_input(out,RUN/"EX-LOCK/split.json"))["fit"])
    support=np.array(summary["support"],bool)
    n=0;xx=[];tt=[];two=[]
    for row in roster:
        assert row["name"] in fit
        path=d/"maps"/(row["name"]+".npz")
        assert sha(open_input(out,path))==row["sha256"]
        with np.load(path,allow_pickle=False) as data:
            x=data["x"];t=data["transitions"];pair=data["pair"]
            both=(pair[:,0]!=pair[:,1])&support[data["bucket"]].all(axis=1)
            two.append(both[t[:,0]])
            t[:,:2]+=n
            xx.append(x);tt.append(t);n+=len(x)
    return np.concatenate(xx),np.concatenate(tt),np.flatnonzero(np.concatenate(two)),support

def fit():
    out=begin("EX-OFF")
    gpu=device();torch.manual_seed(91002)
    x,t,decision,support=database(out)
    assert len(decision)>0
    qa,qb=mlp(2).to(gpu),mlp(2).to(gpu)
    ta,tb=copy.deepcopy(qa).requires_grad_(False),copy.deepcopy(qb).requires_grad_(False)
    v=mlp(1).to(gpu)
    vopt=torch.optim.Adam(v.parameters(),lr=.0005)
    qopt=torch.optim.Adam([*qa.parameters(),*qb.parameters()],lr=.0005)
    rng=np.random.default_rng(91003)
    def tensor(arr):return torch.as_tensor(arr,device=gpu)
    def chosen(q,act):return q.gather(1,act[:,None]).squeeze(1)
    ids_hash=hashlib.sha256()
    for i in range(1,16001):
        ids=rng.integers(len(t),size=512);ids_hash.update(ids.tobytes())
        batch=t[ids];state=tensor(x[batch[:,0]]);a=tensor(batch[:,2]).long()
        with torch.no_grad():
            y=backup(tensor(batch[:,4].astype(np.float32))-.001,tensor(batch[:,3].astype(bool)),v(tensor(x[batch[:,1]])).flatten())
            low=torch.minimum(chosen(ta(state),a),chosen(tb(state),a))
        value_loss=expectile(low-v(state).flatten()).mean()
        vopt.zero_grad(set_to_none=True);value_loss.backward();torch.nn.utils.clip_grad_norm_(v.parameters(),5,error_if_nonfinite=True);vopt.step()
        qloss=F.mse_loss(chosen(qa(state),a),y)+F.mse_loss(chosen(qb(state),a),y)
        qopt.zero_grad(set_to_none=True);qloss.backward()
        for net in (qa,qb):torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
        qopt.step()
        with torch.no_grad():
            for online,target in ((qa,ta),(qb,tb)):
                for src,dst in zip(online.parameters(),target.parameters()):dst.lerp_(src,.01)
        if i==1 or i%1000==0:log(out/"critics.jsonl",dict(update=i,V=value_loss.item(),Q=qloss.item(),peak=torch.cuda.max_memory_reserved()))
    torch.save({n:{k:z.detach().cpu() for k,z in m.state_dict().items()} for n,m in (("Q1",qa),("Q2",qb),("T1",ta),("T2",tb),("V",v))},out/"critics.pt")
    actor=Actor().to(gpu);bc=copy.deepcopy(actor)
    initial=parameter_digest(actor)
    assert initial==parameter_digest(bc)
    stash(out,"base",actor,support,"base")
    stash(out,"initial",actor,support,"learned")
    rng=np.random.default_rng(91004);draw_hash=hashlib.sha256()
    opts=[torch.optim.Adam(m.parameters(),lr=.001) for m in (bc,actor)]
    for i in range(1,6001):
        ids=decision[rng.integers(len(decision),size=512)];draw_hash.update(ids.tobytes())
        batch=t[ids];state=tensor(x[batch[:,0]]);a=tensor(batch[:,2]).long()
        with torch.no_grad():
            advantage=torch.minimum(chosen(ta(state),a),chosen(tb(state),a))-v(state).flatten()
            weight=(3*advantage).clamp(max=np.log(20)).exp()
        if i==1:
            control=copy.deepcopy(actor);op=torch.optim.Adam(control.parameters(),lr=.001)
            test_loss=(torch.ones_like(weight)*F.cross_entropy(control(state),a,reduction="none")).mean()
            op.zero_grad();test_loss.backward();torch.nn.utils.clip_grad_norm_(control.parameters(),5);op.step()
        losses=[]
        for m,opt,w in ((bc,opts[0],torch.ones_like(weight)),(actor,opts[1],weight)):
            loss=(F.cross_entropy(m(state),a,reduction="none")*w).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
            losses.append(loss.detach())
        if i==1:
            assert parameter_digest(control)==parameter_digest(bc)
            with torch.no_grad():
                difference=(bc(state).softmax(-1)-actor(state).softmax(-1)).abs().max().item()
            unit_step=dict(unit_equals_bc=True,weighted_probability_delta=difference,
                           max_weight=weight.max().item(),min_weight=weight.min().item())
        if i==1 or i%500==0:log(out/"extraction.jsonl",dict(update=i,BC=losses[0].item(),IQL=losses[1].item(),peak=torch.cuda.max_memory_reserved()))
    pins={m:stash(out,m,net,support,"learned") for m,net in (("bc",bc),("iql",actor))}
    peak=torch.cuda.max_memory_reserved()
    assert peak<=.85*2**30
    save(out/"summary.json",dict(transitions=len(t),distinct_inputs=len(x),decisions=len(decision),initial=initial,
                                 critic_draws=ids_hash.hexdigest(),shared_actor_draws=draw_hash.hexdigest(),unit_step=unit_step,weights=pins,peak=peak))

if __name__=="__main__":fit()
