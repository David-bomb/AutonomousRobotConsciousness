"""Audit the frozen inverse estimates on actual wave9 prefixes of new untouched training maps."""
from collections import Counter
import json
from banks import HERE,bank,save
from collect import environment
from runtime_local import np,MOVES,eligible,previous
from history import evidence,distribution
from rank import ranked
def audit(split):
    rows={r["geometry"]:r for r in bank(split)}
    source=HERE/("held-"+split+".jsonl")
    cnt=Counter();records=[]
    for item in map(json.loads,source.read_bytes().splitlines()):
        e=environment(rows[item["geometry"]]);h=(None,None);w=len(e.view.memory[0]);start=e.position[0]+e.position[1]*w
        local=Counter()
        for step,sym in enumerate(item["runs"]["parent"]["actions"]):
            v=e.view
            if e.refuels or e.repairs:break
            if eligible(v):
                ev=evidence(v,h)
                if ev is None:local["unresolved"]+=1
                else:
                    c,locald,info,feas,post,goals=ev;k=np.flatnonzero(c[:,0]==start)
                    pr=ranked(v,ev);cc=pr.sum((1,2));tt=pr.sum((0,2));t=int(tt.argmax());p=int(c[cc.argmax(),0])
                    ti=np.arange(85);legal_times=feas.any(0);initial_kind=e.level.fuel<e.level.health
                    kinds=(v.fuel+ti<v.health+ti//2)
                    proved=len(set(kinds[legal_times]))==1 if legal_times.any() else False
                    if proved:assert bool(kinds[legal_times][0])==initial_kind
                    m=bool(len(k) and feas[k[0],step])
                    local.update(states=1,joint_covered=int(m),old_A=int(info[0]==start),rank_A=int(p==start),
                      old_t=int(info[1]==step),rank_t=int(t==step),old_time_error=abs(int(info[1])-step),
                      rank_time_error=abs(t-step),known_A_min_t=int(bool(len(k)) and c[k[0],3]==step),
                      small_resource_type_guaranteed=int(proved))
            h=previous(v);e.step(MOVES[int(sym)])
        records.append(dict(geometry=item["geometry"],statistics=dict(local)));cnt.update(local)
    save(HERE/("held-"+split+".history.json"),dict(counts=dict(cnt),per_map=records))
    print(split,dict(cnt),flush=True)
if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:audit(name)
