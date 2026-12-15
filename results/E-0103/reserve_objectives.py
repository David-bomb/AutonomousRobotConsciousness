"""Две резервные ветви из плана. Награда и интерфейс Navigator общие."""
from collections import defaultdict
import math

METHODS=("dr-grpo","stratified")
REFERENCE_LENGTH=64.
BLEND=.8


def normalized(values):
    mean=sum(values)/len(values)
    sigma=math.sqrt(sum((r-mean)**2 for r in values)/len(values))
    return [(v-mean)/(sigma+1e-4) for v in values]


def adapted_advantages(method,records):
    returns=[r["actual_return"] for r in records]
    if method=="dr-grpo":
        center=sum(returns)/len(returns)
        # Existing GRPO fitter divides each path by its true length. Multiply its
        # coefficient by that length to obtain the fixed denominator in Dr. GRPO.
        return [(r-center)*ride["steps"]/REFERENCE_LENGTH for r,ride in zip(returns,records)]
    if method!="stratified":
        raise ValueError(method)
    global_values=normalized(returns)
    strata=defaultdict(list)
    for i,r in enumerate(records):
        strata[r["refuels"]+r["repairs"]].append(i)
    for indices in strata.values():
        local=normalized([returns[i] for i in indices])
        for i,x in zip(indices,local):
            global_values[i]=BLEND*x+(1-BLEND)*global_values[i]
    return global_values


def check():
    import torch
    from protocol import HERE,digest,save
    # Unequal lengths, a singleton stratum and groups of equal outcomes.
    records=[dict(actual_return=r,steps=t,refuels=f,repairs=0) for r,t,f in ((0.,2,0),(.9,4,0),(1.,1,1))]
    a=adapted_advantages("stratified",records)
    full=normalized([0.,.9,1.])
    local=normalized([0.,.9])
    assert abs(a[2]-(1-BLEND)*full[2])<1e-8
    for i in (0,1):
        assert abs(a[i]-((1-BLEND)*full[i]+BLEND*local[i]))<1e-8
    assert adapted_advantages("stratified",[records[0]]*3)==[0.]*3
    d=adapted_advantages("dr-grpo",records)
    z=torch.tensor([-.2,.1,.4,-.01,-.05,-.3,.12],dtype=torch.float64,requires_grad=True)
    parts=list(z.split([2,4,1]))
    def surrogate(v,adv):
        ratio=v.exp()
        return torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
    actual=-sum(surrogate(v,c).mean() for v,c in zip(parts,d))/len(parts)
    expected=-sum(surrogate(v,row["actual_return"]-1.9/3).sum() for v,row in zip(parts,records))/(len(parts)*REFERENCE_LENGTH)
    ga,=torch.autograd.grad(actual,z,retain_graph=True)
    ge,=torch.autograd.grad(expected,z)
    assert torch.allclose(actual,expected,atol=1e-12) and torch.allclose(ga,ge,atol=1e-12)
    out=dict(implementation=digest(HERE/"reserve_objectives.py"),dr_constant=REFERENCE_LENGTH,
             stratified_alpha=BLEND,population_std=True,local_singleton_zero=True,
             dr_loss=float(actual.detach()),dr_gradient_error=float((ga-ge).abs().max()))
    save(HERE/"reserve-check.json",out)
    print(out,flush=True)


if __name__=="__main__":
    check()
