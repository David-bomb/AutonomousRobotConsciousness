"""Independent maze physics and label checker, using only original grid and action strings."""
from common import HERE,read,write,sha
from collections import Counter,deque,defaultdict
import hashlib
import json
import numpy as np

DXY=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

def fingerprint(grid):
    b=tuple("".join("#" if c=="#" else "." for c in row) for row in grid);forms=[]
    for _ in range(4):
        forms.extend(("\n".join(b),"\n".join(reversed(b))));b=tuple("".join(row) for row in zip(*reversed(b)))
    return hashlib.sha256(min(forms).encode()).hexdigest()

class Ledger:
    def __init__(self,row):
        grid=row["grid"];self.grid=grid;self.start=(row["fuel"],row["health"])
        cells={(x,y) for y,r in enumerate(grid) for x,c in enumerate(r) if c!="#"}
        self.symbol={p:grid[p[1]][p[0]] for p in cells}
        self.source=next(p for p in cells if self.symbol[p]=="A")
        self.edges={}
        for x,y in cells:
            self.edges[(x,y)]={a:(x+dx,y+dy) for a,(dx,dy) in enumerate(DXY)
                               if (x+dx,y+dy) in cells and (x+dx,y) in cells and (x,y+dy) in cells}
        self.distances=[]
        for kind in "FR":
            d={p:0 for p in cells if self.symbol[p]==kind};q=deque(d)
            while q:
                p=q.popleft()
                for other in self.edges[p].values():
                    if other not in d:d[other]=d[p]+1;q.append(other)
            self.distances.append(d)
        self.limit=8*len(grid)*len(grid[0])

    def replay(self,actions,at=(),terminal=True):
        at=set(at);info={};p=self.source;f,h=self.start;old=[None,None];finished="RUNNING";first=None;kinds=set()
        for i,c in enumerate(actions):
            assert finished=="RUNNING";a=int(c);nxt=self.edges[p][a]
            now=[d[p] for d in self.distances];after=[d[nxt] for d in self.distances]
            if i in at:
                labels=[[d[p]-d[self.edges[p][b]] if b in self.edges[p] else -9 for b in range(8)] for d in self.distances]
                info[i]=dict(position=list(p),stock=[f,h],previous=old,gauge=now,next=after,labels=labels,chosen=a)
            old=now;p=nxt;f-=1;h-=int((i+1)%2==0);symbol=self.symbol[p]
            if symbol in "FR":
                first=first or [i+1,symbol];kinds.add(symbol)
                if symbol=="F":f=100
                else:h=100
            if symbol=="B":finished="SUCCESS"
            elif f==0:finished="EMPTY"
            elif h==0:finished="BROKEN"
            elif i+1==self.limit:finished="LIMIT"
        if terminal:assert finished!="RUNNING"
        return dict(outcome=finished,steps=len(actions),first=first,both=len(kinds)==2,end=[list(p),f,h]),info

def main():
    counts=Counter();training=set();perstage={};example_manifest=read(HERE/"examples.json")
    for name,geometry,split,_,checksum in example_manifest["records"]:
        file=HERE/"observations"/(name+".json");assert sha(file)==checksum
        rec=read(file);row=rec["row"];assert geometry==fingerprint(row["grid"]) and geometry not in training
        training.add(geometry);ledger=Ledger(row);samples=rec["samples"]
        metadata,states=ledger.replay(rec["actions"],[s[0] for s in samples],terminal=False)
        assert metadata["outcome"]==rec["status"]
        for i,v,p,y in samples:
            state=states[i];assert list(v[2])==state["position"] and list(v[5:7])==state["gauge"] and list(v[7:9])==state["stock"]
            assert p==state["previous"] and y==state["labels"]
            counts["verified_training_samples"]+=1;counts["verified_legal_training_targets"]+=sum(k!=-9 for ys in y for k in ys)
        counts["replayed_training_actions"]+=len(rec["actions"])
    banks=read(HERE/"banks.json");ex=HERE/"excluded-geometry.txt";past=set(ex.read_text().splitlines())
    assert len(past)==banks["excluded"] and sha(ex)==banks["sha"];assert training<=past
    seen=set();fr=read(HERE/"freeze.json");effects={}
    for stage in ("pick","hold-1","hold-2"):
        path=HERE/(stage+".jsonl");assert banks["banks"][stage]["sha"]==sha(path)
        rows=[json.loads(line) for line in path.read_bytes().splitlines()];keys={r["geometry"] for r in rows}
        assert len(keys)==100 and keys.isdisjoint(past|seen);seen.update(keys);tiers=Counter(r["tier"] for r in rows)
        assert sorted(tiers.values())==[25]*4;stage_count=Counter();counts[stage+"_maps"]=len(rows)
        if stage!="pick":
            direction=np.load(HERE/(stage+"-direction.npz"));meta=direction["meta"];targets=direction["y"]
        effects[stage]=[];tier_success=defaultdict(Counter);mode=fr["primary"]
        for i,row in enumerate(rows):
            trip=read(HERE/("trips-"+stage)/(row["name"]+".json"));ledger=Ledger(row)
            assert trip["geometry"]==row["geometry"]==fingerprint(row["grid"]) and trip["native"]==list(ledger.start)
            for key,z in trip["routes"].items():
                assert hashlib.sha256(z["actions"].encode()).hexdigest()==key
                events={e["step"]-1:e for e in z["events"]};steps=set(events)
                base=key==trip["chosen"]["wave9"];base_d=stage!="pick" and base
                if base_d:steps.update(meta[meta[:,0]==i,3])
                actual,states=ledger.replay(z["actions"],steps)
                assert all(actual[k]==z[k] for k in actual)
                for t,e in events.items():
                    check=states[t]
                    assert all(check[k]==e[k] for k in ("position","stock","previous","gauge","chosen"))
                    assert check["next"]==e["observed_next"] and check["chosen"]!=e["wave9"]
                if base_d:
                    for j in np.flatnonzero(meta[:,0]==i):
                        state=states[meta[j,3]];assert state["chosen"]==meta[j,2] and state["gauge"]==meta[j,4:6].tolist()
                        assert state["stock"]==meta[j,6:8].tolist() and np.array_equal(state["labels"],targets[j])
                        counts["verified_fresh_direction_states"]+=1
                stage_count["distinct_physical_routes"]+=1;stage_count["physical_steps"]+=actual["steps"];stage_count["interventions"]+=len(events)
            stage_count["policy_episodes"]+=len(trip["chosen"])
            for nm in ("wave9",mode):
                route=trip["routes"][trip["chosen"][nm]];tier_success[row["tier"]][nm]+=route["outcome"]=="SUCCESS"
            candidate=trip["routes"][trip["chosen"][mode]];w9=trip["routes"][trip["chosen"]["wave9"]]
            if candidate["events"]:
                event=candidate["events"][0];t=event["step"]-1
                assert candidate["actions"][:t]==w9["actions"][:t] and candidate["actions"][t]!=w9["actions"][t]
                _,prefix=ledger.replay(w9["actions"][:t+1],[t],terminal=False);src=prefix[t]
                effects[stage].append(dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],step=t+1,
                    source=src["position"],resource=src["stock"],gauges=src["gauge"],prior=src["previous"],w9_action=src["chosen"],
                    candidate_action=event["chosen"],w9_next=src["next"],candidate_next=event["observed_next"],
                    w9_outcome=w9["outcome"],candidate_outcome=candidate["outcome"],
                    first_w9=w9["first"],first_candidate=candidate["first"],both_w9=w9["both"],both_candidate=candidate["both"]))
        perstage[stage]=dict(counts=stage_count,tiers=tiers,tier_success=tier_success,raw_bank=sha(path))
    write(HERE/"effect-cases.json",dict(primary=fr["primary"],first_divergences=effects))
    write(HERE/"audit.json",dict(counts=counts,banks=perstage,excluded=len(past),unique_banks=len(seen),training_geometries=len(training),
         learned_source_sizes={k:len(v) for k,v in read(HERE/"direction.json")["metrics"].items()},
         freeze=sha(HERE/"freeze.json"),physical_verification="integer simulation from A, complete status/resource/steps/stations/first-change readings"))
    print("audit",counts,perstage,flush=True)
if __name__=="__main__":main()
