"""Count observationally empty two-step W9 loops that precede a different departure."""
from collections import Counter
import json
from audit_fuel_gradient import Board, Trip
from closed_branch_pilot import source
from prepare_wave3 import HERE, SURVEY, digest, encode, put
from resource_pocket_trials import masks


def screen(i):
    path=SURVEY/"skip-return-screen"/f"{i:05}.json"
    path.parent.mkdir(exist_ok=True)
    if path.is_file():return
    row=json.loads(source()[i])
    rec=json.loads((SURVEY/"late-opportunity-data"/path.name).read_bytes())
    assert rec["geometry"]==row["geometry"]
    b=Board(row);trip=Trip(b);moves=bytes.fromhex(rec["base"]["actions"])
    seq=[];last=rec["first_irreversible"]
    sites=set(b.points["F"]+b.points["R"]+[b.goal])
    for a in moves:
        trip.snapshot()
        seq.append((trip.p,bytes(trip.memory),trip.f,trip.h))
        trip.step(a)
    assert trip.status==rec["base"]["outcome"]
    entries=[]
    for t in range(len(seq)-2):
        p,raw,f,h=seq[t];q=seq[t+1][0]
        if q==p or p in sites or q in sites or seq[t+2][0]!=p or seq[t+1][1]!=raw:continue
        backwards=t>0 and seq[t-1][0]==q and p!=q
        pocket=bool(masks(raw,b.width,b.height,b.goal)[p] & (1<<moves[t]))
        assert all(raw[z]!=63 for z in b.around[q])
        if pocket:assert all(b.lengths[s][q]==b.lengths[s][p]+1 for s in "FR")
        n=0
        while n<8 and t+2*n+2<len(seq):
            if seq[t+2*n+1][0]!=q or seq[t+2*n+2][0]!=p or seq[t+2*n+2][1]!=raw:break
            n+=1
            if moves[t+2*n]!=moves[t]:break
        if not n or moves[t+2*n]==moves[t] or b.table[p][moves[t+2*n]]==p:continue
        assert seq[t+2*n][2:]==(f-2*n,h-n)
        entries.append(dict(step=t,repeats=n,own=moves[t],exit=moves[t+2*n],reverse=backwards,pocket=pocket,
                            live=last is None or t<=last,slack=f-b.lengths["F"][p]))
    put(path,encode(dict(index=i,geometry=row["geometry"],outcome=trip.status,entries=entries)))


def main():
    from concurrent.futures import ProcessPoolExecutor
    from pack_selection_runs import archive
    with ProcessPoolExecutor(2) as pool:list(pool.map(screen,range(600),chunksize=6))
    groups={};files=[];categories=[Counter() for _ in range(5)]
    for i in range(600):
        f=SURVEY/"skip-return-screen"/f"{i:05}.json";files.append(f)
        r=json.loads(f.read_bytes());tag="success" if r["outcome"]=="SUCCESS" else "failure"
        c=groups.setdefault(tag,Counter());c["maps"]+=1
        for key,select in (("all",lambda e: True),("live",lambda e:e["live"]),
                           ("known_live",lambda e:e["live"] and (e["pocket"] or e["reverse"])),
                           ("reverse_live",lambda e:e["live"] and e["reverse"]),
                           ("pocket_live",lambda e:e["live"] and e["pocket"])):
            es=[e for e in r["entries"] if select(e)]
            c[key+"_maps"]+=bool(es);c[key+"_steps"]+=len(es)
        z=json.loads((SURVEY/"resource-pocket-trips"/f.name).read_bytes())
        for k,arm in z["arms"].items():
            categories[int(k)][arm["outcome"]]+=1
            if arm["outcome"]!="SUCCESS" and r["outcome"]=="SUCCESS":
                categories[int(k)]["lost_"+arm["outcome"]]+=1
    archive("skip-return-screen",files)
    record=dict(groups=groups,pocket_outcomes=categories,proceed=groups["failure"]["known_live_maps"]>=6,
                plan=digest(HERE/"skip-return-plan.json"),archive=digest(HERE/"skip-return-screen.zip"))
    put(SURVEY/"skip-return-screen.json",encode(record));print(record,flush=True)


if __name__=="__main__":main()
