"""Independent movement, resources, service ordering and comparison of measured sibling endpoints."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import sys
from seq_banks import HERE,rows,put,sha
from contact_audit import Board
from seq_fit import target

def mark(board,state,kind,status,start):
    p,f,h,t=state
    return dict(kind=kind or status,step=t,length=t-start,position=board.pos(p),fuel=f,health=h,status=status)
def value(output):return float(target(output)[7])
def good(output):return output["status"] in ("RUNNING","SUCCESS")
def rank(runs,scope,original,prior):
    if prior and scope=="short":return original
    vals={a:value(r["next_event" if scope=="short" else "long"]) for a,r in runs.items()};top=max(vals.values())
    return original if vals[original]==top else min(a for a,v in vals.items() if v==top)
def run(split):
    total=Counter();edges=Counter();kinds=Counter();public=Counter();changes={};race=Counter();full={};examples=[];twins=[];maps={}
    bank=rows(split)
    for off in range(0,len(bank),10):
        f=HERE/"branches"/f"{split}-{off:04}.json";records=json.loads(f.read_bytes())
        assert sha(f.with_suffix(".npz"))==records["tensors"]
        for c,row in zip(records["maps"],bank[off:off+10],strict=True):
            assert c["geometry"]==row["geometry"]
            b=Board(row);base=bytes.fromhex(c["baseline"]);st=b.origin();states={};prior=None;end=None;total["maps"]+=1
            for a in base:
                p,u,h,t=st;states[t]=(st,prior);st,k,status=b.go(st,a)
                if status!="RUNNING" or (k and prior and k!=prior):
                    assert st[3]==len(base);end=mark(b,st,k,status,0)
                if k and not prior:prior=k
            assert end==c["baseline_end"]
            ownmap=Counter()
            for fork in c["states"]:
                t=fork["step"];root,prior=states[t];p,fuel,health,_=root
                assert b.pos(p)==fork["position"] and [fuel,health,prior]==[fork["fuel"],fork["health"],fork["prior"]]
                runs={int(k):v for k,v in fork["actions"].items()};legal={a for a,d in enumerate(b.edges[p]) if d!=p}
                assert set(runs)==legal and len(legal)>=2
                phase=prior or "pre";public[phase+"/"+str(fork["public_phase"])]+=1;total["forks/"+phase]+=1;ownmap["forks/"+phase]+=1
                for a,r in runs.items():
                    state=root;service=prior;events=[];next_event=None;long=None;seq=bytes.fromhex(r["moves"]);assert seq[0]==a
                    for off2,m in enumerate(seq,1):
                        state,k,status=b.go(state,m)
                        if k:events.append([state[3],k,*b.pos(state[0]),state[1],state[2]])
                        if next_event is None and (k or status!="RUNNING"):next_event=mark(b,state,k,status,t)
                        if status!="RUNNING" or (k and service and k!=service):
                            assert off2==len(seq);long=mark(b,state,k,status,t)
                        if k and not service:service=k
                    assert [next_event,long,events]==[r["next_event"],r["long"],r["services"]]
                    assert (prior is None)==r["short_observed_before_first"]
                    tag=lambda e:e["status"] if e["status"]!="RUNNING" else e["kind"]
                    kinds[phase+"/"+tag(next_event)+" -> "+tag(long)]+=1
                    total["branches/"+phase]+=1;total["steps/"+phase]+=len(seq);ownmap["actions/"+phase]+=1
                    if len(events)>len({u[1] for u in events}):total["repeated_same_service/"+phase]+=1
                    if prior is None and good(next_event) and not good(long):total["good_first_lost_before_opposite"]+=1
                    if "archived_full_outcome" in r:edges[tag(next_event)+"/"+tag(long)+"/"+r["archived_full_outcome"]]+=1
                old=fork["W9"];chosen={k:rank(runs,k,old,prior) for k in ("short","long")};chosen["W9"]=old
                for name,a in chosen.items():
                    out=changes.setdefault(phase+"/"+name,Counter());g=good(runs[a]["long"]);w=good(runs[old]["long"])
                    out["forks"]+=1;out["reaches_long"]+=g;out["gains_vs_W9"]+=g and not w;out["losses_vs_W9"]+=w and not g
                    if "archived_full_outcome" in runs[a]:
                        s=runs[a]["archived_full_outcome"]=="SUCCESS";o=runs[old]["archived_full_outcome"]=="SUCCESS";d=full.setdefault(name,Counter())
                        d["forks"]+=1;d["success"]+=s;d["gains_vs_W9"]+=s and not o;d["losses_vs_W9"]+=o and not s
                for a,h in combinations(runs,2):
                    ra,rb=runs[a],runs[h];sa,sb=ra["next_event"],rb["next_event"];la,lb=ra["long"],rb["long"]
                    if prior is None:
                        dv=value(sa)-value(sb);g1,g2=good(la),good(lb)
                        if abs(dv)>1e-6:
                            race["strict_short_value_pairs"]+=1;race["better_short_loses_long"]+=((dv>0 and not g1 and g2) or (dv<0 and g1 and not g2))
                            race["better_short_gains_long"]+=((dv>0 and g1 and not g2) or (dv<0 and not g1 and g2))
                        if sa==sb and good(sa):
                            race["identical_first"]+=1;race["identical_first_opposite_long"]+=g1!=g2
                            if g1!=g2 and len(twins)<35:twins.append([c["name"],c["geometry"],t,a,h,sa,la,lb])
                    elif good(la)!=good(lb):race["post_fork_sibling_contrasts_"+prior]+=1
                if len(examples)<90 and ((prior and len({good(r["long"]) for r in runs.values()})>1) or
                   (not prior and good(runs[chosen["short"]]["long"])!=good(runs[chosen["long"]]["long"]))):
                    examples.append(dict(name=c["name"],geometry=c["geometry"],step=t,phase=phase,chosen=chosen,runs=runs))
            maps[c["geometry"]]=ownmap
    put(HERE/(split+"-audit.json"),dict(totals=total,transitions=kinds,public_phase_counts=public,oracle_choices=changes,archived_real_terminal=full,
        archive_endpoint_conditions=edges,pairwise=race,counterexamples=examples,identical_first_counterexamples=twins,maps=maps))
    print(split,total,flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]:run(s)
