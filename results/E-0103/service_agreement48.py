"""Совпадающие физические префиксы поездок в поворотах train. Сверка наград альтернатив."""
from pathlib import Path
import sys
import torch
from collections import Counter
from protocol import HERE,digest,course,read
from service_postcredit48_v2 import data_of,BANK,SOURCE
from service_post48 import mask
from rotation_probe import action_map
from frontier_data import FOLDER

OUT=HERE/"agreement48"

def available(z):
    matrix=torch.as_tensor(mask({k:v.numpy()for k,v in z.items()if k in ("q","step","action")}))
    matrix.scatter_(1,z["action"][:,None],True)
    return matrix

def paired(native,other,g):
    # First divergence is included: all physical commands leading to that observation agree.
    x,(a,b,r),rescue=native
    y,(d,e,t),_=other
    mapping=torch.tensor(action_map(g,False))
    inverse=torch.argsort(mapping)
    assert torch.equal(inverse[mapping],torch.arange(8))
    starts=torch.where(y["step"]==0)[0]
    j=starts[x["index"]]+x["step"]
    safe=j.clamp(max=len(d)-1)
    exists=(j<len(d))&(y["index"][safe]==x["index"])
    mismatch=(~exists)|(a!=inverse[d[safe]])
    before=mismatch.long().cumsum(0)-mismatch.long()
    shared=exists&(before==before[b])
    ii=torch.where(shared)[0]
    jj=j[shared]
    assert (x["step"][ii]==0).sum()==960
    assert torch.equal(x["step"][ii],y["step"][jj])
    assert torch.equal(x["index"][ii],y["index"][jj])
    # Pair only observations with the same prior action and the same public F/R lengths.
    assert torch.equal(x["head"][ii,548:552],y["head"][jj,548:552])
    assert torch.equal(x["head"][ii,615:623],y["head"][jj,615:623][:,mapping])
    view=x["head"][ii,552:615].reshape(-1,3,3,7)
    assert torch.equal(view.rot90(-g,(1,2)),y["head"][jj,552:615].reshape(-1,3,3,7))
    ok=available(y)
    # The unmodified action represents its complete rollout at every position.
    actual=t.clone()
    terminal=t.gather(1,d[:,None])[:,0]
    by_parent=terminal.new_zeros(960).scatter_add_(0,y["index"],terminal)
    actual.scatter_(1,d[:,None],by_parent[y["index"]][:,None])
    result=torch.full_like(r,-1.)
    result[ii]=torch.where(ok[jj],actual[jj],-1.)[:,mapping]
    assert ((result[x["step"]==0])>=0).all()
    assert (result[~shared]<0).all()
    return result,shared

def summary(items):
    z,(a,b,r),rescue=items[0]
    idx=z["index"]
    lost=z["won"]==0
    pre=z["step"]==0
    allowed=available(z)
    allowed.scatter_(1,a[:,None],False)
    rescue_action=allowed&(r>0)&lost[:,None]
    saved=allowed&(r>0)&~lost[:,None]
    failed=allowed&(r==0)&~lost[:,None]
    def group(m):
        return dict(actions=int(m.sum()),parents=int(idx[m.any(1)].unique().numel()),
                    close=int(idx[(m&(z["q"].amax(1,keepdim=True)-z["q"]<=.10)).any(1)].unique().numel()),
                    first=int((m.any(1)&pre).sum()),later=int(idx[m.any(1)&~pre].unique().numel()))
    pairs=[paired(items[0],items[g],g) for g in range(1,len(items))]
    outcome=torch.stack([x[0]for x in pairs])
    coverage=torch.stack([x[1]for x in pairs])
    info={}
    for k,m in (("rescue",rescue_action),("retained",saved),("risk",failed)):
        info[k]=dict(native=group(m),known=group(m&(outcome>=0).any(0)),
                     unknown=group(m&(outcome<0).all(0)),another_win=group(m&(outcome>0).any(0)),
                     another_failure=group(m&(outcome==0).any(0)),all_win=group(m&(outcome>0).all(0)),
                     win_only=group(m&(outcome>0).any(0)&~(outcome==0).any(0)))
    return outcome,dict(comparable=[int(k.sum())for k in coverage],views=len(a),sections=info)

@torch.inference_mode()
def main(n):
    assert 2<=n<=4
    torch.set_num_threads(1)
    _,stats=summary([data_of(g)for g in range(n)])
    course.register(OUT/f"count-{n}.json",dict(driver=digest(Path(__file__)),measurement=digest(HERE/"service_postcredit48_v2.py"),
        source={g:digest(BANK/str(g)/"result.json")for g in range(n)},train=digest(FOLDER/"train.json"),weights=digest(SOURCE/"weights.pt"),
        meaning="Compare only observed ordered prefixes with identical inverse-mapped actions, including the first split. Check view, service distances and previous actions. Both greedy and physically measured choices count. Unknown means this action or the prefix was not recorded. A parent can appear in more than one count.",**stats))
    print(stats["comparable"],stats["sections"]["rescue"],flush=True)

if __name__=="__main__":main(int(sys.argv[1]))
