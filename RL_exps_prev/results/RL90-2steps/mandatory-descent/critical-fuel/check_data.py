from collections import Counter
import json,hashlib,sys
from common import HERE,rows,read,write,sha,restore,legal,MOVES
from domain import order,station_mask,allowed_state
from ledger import Ledger,fingerprint
def domain_check(board,view,old,legal_moves,row=None):
    w=len(view.memory[0]);p=view.position[1]*w+view.position[0];dx,dy=view.last_move.value if view.moved else (0,0)
    prev=p-dx-w*dy;now=view.fuel_distance,view.repair_distance;masks=[];aggregate=0
    for a in legal_moves:
        dx,dy=MOVES[a].value;q=p+dx+w*dy;mask=station_mask(board,p,q,prev,now,old,view.fuel,view.health);masks.append(mask);aggregate|=mask
    return aggregate,masks
def verify(i):
    total=Counter();manifest=[]
    for row in rows(i):
        p=HERE/f"samples-{i}"/(row["name"]+".json");z=read(p);dest=HERE/f"data-audit-{i}"/(row["name"]+".json")
        if not dest.exists():
            l=Ledger(row);assert fingerprint(row["grid"])==z["geometry"]==row["geometry"];c=Counter()
            obs=z["observations"];g=tuple(s.replace("A",".") for s in row["grid"]);w=len(g[0]);h=len(g)
            goal=next(i for i,s in enumerate("".join(g)) if s=="B");full=order.board("".join(g).encode(),w,h,goal) if obs else None
            for m,tr in z["policies"].items():
                word=tr["actions"];meta,_=l.replay(word,terminal=False);c["prefixes"]+=1;c["native_steps"]+=len(word)
                assert tr["status"]==meta["outcome"]
                p0=l.source;hit=False
                for j,a in enumerate(word):
                    p0=l.edges[p0][int(a)]
                    if l.symbol[p0]=="F":assert j+1==len(word);hit=True
                assert hit==tr["F"]
            source=z["policies"]["w9"];other=next(t for m,t in z["policies"].items() if m!="w9")
            c["novel_after_own_action"]+=len(set(other["states"])-set(source["states"]));c["maps_with_novel"]+=bool(set(other["states"])-set(source["states"]))
            c["first_stage_maps"]+=bool(obs)
            for k,e in obs.items():
                v=restore(e["obs"]);old=tuple(e["old"]);a=e["own"];word=e["word"];assert len(word)==e["step"] and allowed_state(v,old)
                _,s=l.replay(word+str(a),[len(word)],terminal=False);state=s[len(word)]
                assert state["gauge"]==e["obs"][5:7] and state["position"]==e["obs"][2] and state["stock"]==e["obs"][7:9] and state["previous"]==e["old"]
                trues=[a for a,d in enumerate(state["labels"][0]) if d==1];assert trues==e["truth"]
                valid=[a for a,d in enumerate(state["labels"][0]) if d!=-9];assert valid==e["legal"]==legal(v)
                public=order.board("".join(v.memory).encode(),w,h,goal);union,mm=domain_check(public,v,old,valid);_,real=domain_check(full,v,old,valid)
                assert union in (1,2,3) and all(x&y==y for x,y in zip(mm,real))
                c["states"]+=1;c["legal_labels"]+=len(valid);c["public_order_tests"]+=len(valid);c["unique_named_F"]+=union in (1,2);c["multiple_descent"]+=len(trues)>1
                if v.moved:
                    dx,dy=v.last_move.value;reverse=next(a for a,m in enumerate(MOVES) if m.value==(-dx,-dy))
                    assert (reverse in trues)==(old[0]==v.fuel_distance-1);c["exact_reverse"]+=1
            write(dest,dict(source=sha(p),counts=c))
        a=read(dest);assert a["source"]==sha(p);total.update(a["counts"]);manifest.append([row["geometry"],sha(dest)])
    write(HERE/f"data-audit-{i}.json",dict(counts=total,records=manifest));print("labels",i,total,flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]:verify(int(s))
