"""Переносимость первой команды при неизменном продолжении, отдельно на проигрышах."""
from pathlib import Path
import torch

from service_start176_d4 import ACTOR,OUT,verified
from rotation_probe import action_map
from protocol import digest,read,course


def describe(mask,successful,initial,aligned,original):
    # All tensors aligned to native direction, shape [parents, orientations, 8] except original.
    assert successful.shape==initial.shape==aligned.shape
    feasible=successful.any(2)
    greedy=(initial&successful).any(2)
    eligible=successful[:,1:]
    win=aligned[:,1:]
    def count(t):return int(t[mask].sum())
    base=original.any(1)
    result=dict(maps=int(mask.sum()),greedy=count(greedy[:,0]),first_possible=count(base),
        self_in_all=count(greedy.all(1)),self_in_any=count(greedy.any(1)),
        any_in_all=count(feasible.all(1)),any_in_any=count(feasible.any(1)),
        only_elsewhere=count(feasible.any(1)&~base),per_orientation=[count(feasible[:,j])for j in range(len(feasible[0]))],
        nonnative_wins=count(eligible),first_transfers=count(win),
        usable_parents=count(win.any(2).any(1)),mapped_self=count(eligible&initial[:,1:]),
        first_self_only=count(win&initial[:,1:]),usable_self_parents=count((win&initial[:,1:]).any(2).any(1)))
    assert result["any_in_any"]==result["first_possible"]+result["only_elsewhere"]
    assert result["usable_parents"]<=result["first_possible"]
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    z,x,q,r=verified()
    assert len(x)==7680
    order=torch.tensor([action_map(g%4,g>=4)for g in range(8)])
    probs=q.reshape(960,8,8)
    success=r.reshape(960,8,8)>0
    first=torch.nn.functional.one_hot(probs.argmax(2),8).bool()
    aligned=order[None].expand(960,-1,-1)
    first=first.gather(2,aligned)
    success=success.gather(2,aligned)
    original=success[:,0]
    assert torch.equal(original,z["r"]>0)
    good=(original&first[:,0]).any(1)
    assert torch.equal(good,z["base"]>0)
    summary={}
    for n in (4,8):
        mask=success[:,:n]
        maps={}
        for name,subset in (("all",torch.ones(960,dtype=torch.bool)),("greedy_wins",good),
                             ("greedy_loss",~good),("fit",z["fit"]),("unused",~z["fit"])):
            maps[name]=describe(subset,mask,first[:,:n],mask&original[:,None],original)
        summary[str(n)]=maps
        for key in ("all","greedy_loss"):print(n,key,maps[key])
    full=summary["8"]["all"]
    src=read(OUT/"result.json")
    assert full["any_in_any"]==src["parents"]["any"]==638
    assert full["first_transfers"]==sum(m["first_alone"]for m in src["counts"][1:])
    assert full["nonnative_wins"]==sum(m["wins"]for m in src["counts"][1:])
    assert full["usable_parents"]==sum(p["usable_parents"]for k,p in summary["8"].items() if k in ("fit","unused"))
    course.register(OUT/"transfer.json",dict(code=digest(Path(__file__)),actor=digest(ACTOR/"weights.pt"),
        source=digest(OUT/"result.json"),summary=summary,
        definition="Nonnative wins include all eight imposed first actions and own continuation. "
        "Mapped self counts only wins where the first action was chosen by the same model on the transformed map. "
        "The original greedy win/failure partition depends only on the unmodified orientation."))


if __name__=="__main__":
    main()
