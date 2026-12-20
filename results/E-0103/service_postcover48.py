"""Перенос удачных поездок между ориентациями одних и тех же 960 карт train."""
from pathlib import Path
from collections import Counter
import sys
import torch
from protocol import HERE,digest,course,read
from service_postcredit48_v2 import data_of,BANK,SOURCE
from service_post48 import rows_of
from rotation_probe import action_map
from frontier_data import FOLDER

def count(v):return int(v.sum())
def diff(a,b):
    return dict(both=count(a&b),lost=count(a&~b),added=count(b&~a),neither=count(~a&~b))

@torch.inference_mode()
def main(n):
    assert 2<=n<=4
    torch.set_num_threads(1)
    original=read(FOLDER/"train.json")["native"]
    assert len(set(m["task_id"]for m in original))==len(original)==960
    rows=[]
    for g in range(n):
        z,(a,b,r),rescue=data_of(g)
        native,rot,tapes,first=rows_of(g)
        assert original==native
        parent=z["index"]
        pos=z["step"]
        assert torch.equal(parent[pos==0],torch.arange(960))
        v=z["won"][pos==0].bool()
        flags={}
        for tag,where in {"any":pos>=0,"start":pos==0,"later":pos>0}.items():
            ok=v.clone()
            ok[parent[where&(r.max(1).values>0)]]=True
            flags[tag]=ok
        assert torch.equal(flags["any"],flags["start"]|flags["later"])
        ct=read(BANK/str(g)/"result.json")["counts"]
        assert count(v)==ct["original"]
        assert count(flags["any"]&~v)==ct["rescue_parents"]
        assert count(flags["start"]&~v)==ct["rescue_first"]
        assert count(flags["later"]&~v)==ct["rescue_later"]
        inv=torch.argsort(torch.tensor(action_map(g,False)))
        first_moves=inv[a[pos==0]]
        success_sequences=["".join(str(int(inv[int(t)])) for t in ride["commands"])if ride["success"]else "" for ride in tapes]
        assert all(not u or len(u)==t["steps"] for u,t in zip(success_sequences,tapes,strict=True))
        rows.append(dict(greedy=v,**flags,first_move=first_moves,sequences=success_sequences))
    result=dict(source={g:digest(BANK/str(g)/"result.json")for g in range(n)},driver=digest(Path(__file__)),
        actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),rotations=n,parents=960,
        meaning="These are counts of distinct train parents with at least one successful observed tape, not a single-policy score. All actions were mapped back to the original coordinates. The first- and later-action sets include already successful greedy rides.")
    for key in ("greedy","any","start","later"):
        values=torch.stack([p[key]for p in rows])
        result[key]=dict(by_orientation=values.sum(1).tolist(),count_histogram=dict(Counter(values.sum(0).tolist())),
            union=count(values.any(0)),intersection=count(values.all(0)),paired=[diff(values[0],x)for x in values[1:]])
    z=rows[0]
    result["paired"]=[]
    for y in rows[1:]:
        eq=z["first_move"]==y["first_move"]
        same=sum(a==b and a!=""for a,b in zip(z["sequences"],y["sequences"],strict=True))
        result["paired"].append(dict(same_first=count(eq),same_winning_tape=same,
            different_first_common_wins=count(z["greedy"]&y["greedy"]&~eq),
            same_first_gained=count(~z["greedy"]&y["greedy"]&eq),
            greedy_adds_unseen_by_one_change=count(~z["any"]&y["greedy"])))
    course.register(BANK/f"coverage-{n}.json",result)
    print({k:v for k,v in result.items()if k in ("greedy","any","start","later","paired")},flush=True)

if __name__=="__main__":main(int(sys.argv[1]))
