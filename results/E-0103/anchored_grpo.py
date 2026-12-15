"""GRPO с точной категориальной KL к замороженному донору на восьми командах."""
from unittest.mock import patch
import torch

import retry_course as retry
from objectives import token_loss, update
from policy_impl import Navigator
from protocol import DONORS, HERE, SEED, course, digest, read
from runtime import tensors

OUT=HERE/"anchored-grpo"
BETAS={"retry-anchor-005":.05,"retry-anchor-020":.2}


class TargetSchedule(retry.RetrySchedule):
    def begin_block(self,cfg):
        super().begin_block(cfg)
        self.variant="retry-greedy"


def criterion(scores,reference,actions,old,adv,weight,beta):
    logp=scores.log_softmax(1)
    current=logp.gather(1,actions[:,None])[:,0]
    actor,clipped=token_loss("grpo",current,old,adv,weight,1.)
    kl=(logp.exp()*(logp-reference)).sum(1)
    return actor+beta*(weight*kl).mean(),clipped


def fitter(reference,beta):
    def fit(learner,paths,adv,method):
        assert method=="grpo" and beta>0
        count=sum(map(len,paths))
        rows=[]
        unique={}
        for path,a in zip(paths,adv,strict=True):
            weight=count/(len(paths)*len(path))
            for state,action,old in path:
                ident=id(state)
                unique[ident]=state
                rows.append((state,action,old,a,weight,ident))
        batch=learner.cfg["batch"]
        cache={}
        keys=list(unique)
        with torch.no_grad():
            for i in range(0,len(keys),batch):
                part=keys[i:i+batch]
                out=(reference(*tensors([unique[k] for k in part]))/.25).log_softmax(1)
                cache.update(zip(part,out.unbind()))
        stats=[]
        for _ in range(2):
            learner.rng.shuffle(rows)
            for i in range(0,count,batch):
                part=rows[i:i+batch]
                states,actions,old,a,w,ids=zip(*part)
                scores=learner.net(*tensors(states))/.25
                loss,clipped=criterion(scores,torch.stack([cache[k] for k in ids]),
                    torch.tensor(actions,device=scores.device),scores.new_tensor(old),scores.new_tensor(a),scores.new_tensor(w),beta)
                learner.optim.zero_grad(set_to_none=True)
                loss.backward()
                stats.append((float(loss.detach()),float(clipped),update(learner)))
        return stats
    return fit


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"mean-transfer/complete.json").exists()
    check=read(OUT/"check.json")
    assert check["source"]==digest(HERE/"anchored_grpo.py")
    reg=dict(seed=SEED,origin="E-0102 GRPO",group=4,lr=.0001,T=.25,epochs=2,device="cuda",
             loss="clipped GRPO plus beta times exact reverse categorical KL(current || fixed E-0102 donor), eight actions, both at T=.25; same 1/(G * trajectory_length) weights",
             betas=BETAS,control="retry-greedy",first=retry.BUDGETS[:3],
             extra="if above 24 and same-budget control: extend to 524288; repeat best budget on seed+1",
             donor=digest(DONORS["grpo"]),train=digest(retry.FOLDER/"train.json"),selection=digest(retry.OUT/"candidates.json"),
             code={f:digest(HERE/f) for f in ("anchored_grpo.py","retry_course.py","night.py","objectives.py")})
    course.register(OUT/"registration.json",reg)
    bank=read(HERE/"train-pools.json")
    bank.update(read(retry.FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    labels=read(retry.OUT/"candidates.json")["labels"]
    tasks={tid:rows[tid] for tid in labels}
    assert len(tasks)==720 and all("train" in r["name"] for r in rows.values())
    ref=Navigator().cuda().eval()
    ref.load_state_dict(torch.load(DONORS["grpo"],weights_only=True,map_location="cuda")["state"])
    ref.requires_grad_(False)
    results=[]
    def execute(seed,budget,variant,schedule):
        with patch.object(retry,"VARIANTS",(variant,)),patch.object(retry,"RetrySchedule",schedule):
            return retry.run_pair(seed,budget,bank,rows,tasks,labels)
    def pair(seed,budget,v):
        c=execute(seed,budget,"retry-greedy",retry.RetrySchedule)
        if (HERE/"verified-target.json").exists():
            return
        with patch("night.fit",fitter(ref,BETAS[v])):
            arm=execute(seed,budget,v,TargetSchedule)
        if (HERE/"verified-target.json").exists():
            return
        assert arm[-1]["budget"]==c[-1]["budget"]==budget
        results.append(dict(seed=seed,budget=budget,variant=v,dev=arm[-1][v],control=c[-1]["retry-greedy"]))
    for b in retry.BUDGETS[:3]:
        for v in BETAS:
            pair(SEED,b,v)
            if (HERE/"verified-target.json").exists():
                return
    for v in BETAS:
        def promising(r):
            return r["seed"]==SEED and r["variant"]==v and r["dev"]>max(24,r["control"])
        if any(promising(r) for r in results):
            pair(SEED,retry.BUDGETS[-1],v)
            if (HERE/"verified-target.json").exists():
                return
            winner=max((r for r in results if promising(r)),key=lambda r:(r["dev"],-r["budget"]))
            for b in retry.BUDGETS:
                pair(SEED+1,b,v)
                if (HERE/"verified-target.json").exists():
                    return
                if b==winner["budget"]:
                    break
    course.register(OUT/"complete.json",dict(comparisons=results))


if __name__=="__main__":
    from anchored_grpo import main as execute_main
    execute_main()
