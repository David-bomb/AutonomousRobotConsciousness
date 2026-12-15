"""В каких случаях сети 181 и 176 дополняют друг друга первым действием на train."""
from pathlib import Path
import torch

from service_startdelta49 import data,ACTOR,TEACHER,TAG,DATA,COLUMNS
from protocol import HERE,digest,course
from policy_impl import MOVES

OUT=HERE/"start-rescue49"


def labels(z):
    success=z["r"]>0
    teacher=z["desired"].argmax(1)
    idx=torch.arange(len(teacher),device=teacher.device)
    lost=z["base"]==0
    rescue=lost&success.any(1)
    chosen=z["q"].masked_fill(~success,-torch.inf).argmax(1)
    target=success[idx,teacher]&lost
    return dict(teacher=(target,teacher),matched=(target,chosen),all=(rescue,chosen))


def profile(z,subset):
    i=torch.arange(960,device=subset.device)
    (gain,target),(shared,closest),(possible,alt)=labels(z).values()
    assert torch.equal(shared,gain)
    keep=z["base"]>0
    after=z["r"][i,target]>0
    diff=target!=z["a"]
    assert torch.equal(after&~keep,gain)
    assert torch.equal(z["r"][i,z["a"]],z["base"])
    assert torch.equal(possible&~gain,possible&~after)
    loss=keep&~after
    n=lambda b:int((b&subset).sum())
    q=z["q"]
    gaps=lambda a,cond:(q.max(1).values-q[i,a])[cond&subset]
    out={}
    for name,(pool,a) in labels(z).items():
        gap=gaps(a,pool)
        assert len(gap)>0 and gap.min()>=0
        out[name]=dict(maps=len(gap),mean_gap=float(gap.mean()),median_gap=float(gap.median()),
            directions={m.name:n(pool&(a==k))for k,m in enumerate(MOVES)},same=n(pool&(target==a)),
            n_axial=n(pool&(a<4)),oppose=n(pool&(z["a"]<4)&(a==(z["a"]+2)%4)),
            multi=n(pool&((z["r"]>0).sum(1)>1)))
    return dict(count=int(subset.sum()),original=n(keep),changed=n(diff),gained=n(gain),loss=n(loss),
        unaltered_wins=n(keep&~diff),changed_wins=n(keep&diff&after),after=n(after),
        before_first_finish=n(possible),reversal_gain=n(gain&(z["a"]<4)&(target==(z["a"]+2)%4)),
        reversal_loss=n(loss&(z["a"]<4)&(target==(z["a"]+2)%4)),labels=out)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    reg=dict(code=digest(Path(__file__)),driver=digest(HERE/"service_startdelta49.py"),
        actor=digest(ACTOR/"weights.pt"),teacher=digest(TEACHER/"weights.pt"),outcomes=digest(DATA/TAG/"result.json"),
        design="Only native training initial states, retain the phase 176 continuation. Compare " 
        "the first command of phase 181 to the highest-scoring successful action of 176 on "
        "the same failed starts or all training failures rescued by the first command. Index % 5 == 0 diagnostic only.")
    course.register(OUT/"registration.json",reg)
    z=data("cpu")
    profiles={k:profile(z,v)for k,v in (("fit",z["fit"]),("unused",~z["fit"]))}
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),profiles=profiles))
    for k,v in profiles.items():print(k,v)


if __name__=="__main__":
    main()
