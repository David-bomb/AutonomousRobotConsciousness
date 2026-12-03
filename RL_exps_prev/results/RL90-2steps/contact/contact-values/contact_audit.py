"""Separate resource/movement replay and oracle-distance checks using only raw map rows and action codes."""
from collections import Counter,defaultdict,deque
from itertools import combinations
from hashlib import sha256
import json
import sys
from zipfile import ZipFile
import numpy as np
from contact_banks import HERE,OLD,rows,put,sha
MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
class Board:
    def __init__(self,r):
        grid=r["grid"];w=len(grid[0]);h=len(grid);self.w=w;self.n=w*h;self.cells="".join(grid)
        self.start=self.cells.index("A");self.goal=self.cells.index("B")
        self.sites=[i for cls in "FR" for i,c in enumerate(self.cells) if c==cls]
        self.special=set(self.sites)|{self.goal};self.edges={};self.fuel=r["fuel"];self.health=r["health"]
        def road(x,y):return 0<=x<w and 0<=y<h and grid[y][x]!="#"
        for p,c in enumerate(self.cells):
            if c=="#":continue
            y,x=divmod(p,w)
            self.edges[p]=tuple(p+dx+w*dy if road(x+dx,y+dy) and
                (not dx or not dy or (road(x+dx,y) and road(x,y+dy))) else p for dx,dy in MOVES)
    def distance(self,origins,stop):
        ds={p:0 for p in origins};q=deque(origins);sources=set(origins)
        while q:
            p=q.popleft()
            if p not in sources and p in stop:continue
            for nxt in self.edges[p]:
                if nxt not in ds:ds[nxt]=ds[p]+1;q.append(nxt)
        return ds
    def go(self,st,a):
        p,f,h,t=st;q=self.edges[p][a];f-=1;h-=int((t+1)%2==0)
        service=self.cells[q] if p!=q and q in self.sites else None
        if service=="F":f=100
        if service=="R":h=100
        status="SUCCESS" if q==self.goal else "EMPTY" if f==0 else "BROKEN" if h==0 else "LIMIT" if t+1==8*self.n else "RUNNING"
        return (q,f,h,t+1),service,status
    def pos(self,p):return [p%self.w,p//self.w]
    def origin(self):return self.start,self.fuel,self.health,0

def full_replay(b,actions):
    state=b.origin();hits=Counter();first={};status="RUNNING"
    for a in actions:
        assert status=="RUNNING"
        state,kind,status=b.go(state,a)
        if kind:
            hits[kind]+=1;p,f,h,t=state;first.setdefault(kind,dict(step=t,position=b.pos(p),fuel=f,health=h))
    p,f,h,t=state
    return dict(steps=t,outcome=status,terminal=[*b.pos(p),f,h],refuels=hits["F"],repairs=hits["R"],first=first)

def after_contact_possible(b,start):
    # Independent unit-cell search; dominated resource pairs at the same position and parity have no advantage.
    q=deque([start]);front=defaultdict(list)
    while q:
        p,f,h,t=q.popleft()
        if min(f,h)<=0:continue
        key=(p,t%2);vals=front[key]
        if any(ff>=f and hh>=h for ff,hh in vals):continue
        front[key]=[(ff,hh) for ff,hh in vals if not(f>=ff and h>=hh)]+[(f,h)]
        for a,x in enumerate(b.edges[p]):
            if x==p:continue
            nex,_,s=b.go((p,f,h,t),a)
            if s=="SUCCESS":return True
            if s=="RUNNING":q.append(nex)
    return False

def summarize_branches(split):
    data=HERE/"branches";rr=rows(split);by={r["geometry"]:r for r in rr}
    archive=[ZipFile(OLD/k) for k in ("initial-branch-trips.zip","early-physical-trips.zip")] if split=="archived" else None
    ids={r["geometry"]:i for i,r in enumerate(rr)}
    totals=Counter();compare=Counter();types=Counter();excess=[];lengths=[];examples=[];rare=[];checks=[]
    for file in sorted(data.glob(split+"-*.json")):
        record=json.loads(file.read_bytes());assert sha(file.with_suffix(".npz"))==record["feature_sha256"]
        for case in record["maps"]:
            row=by[case["geometry"]];b=Board(row);totals["maps"]+=1
            near=[b.distance(b.sites[:2],set()),b.distance(b.sites[2:],set())]
            legs=[b.distance([p],b.special) for p in b.sites]
            indexed=ids[case["geometry"]];checked=False
            if archive:
                name=f"{indexed:05}.json";initial=json.loads(archive[0].read(name));raw=json.loads(archive[1].read(name))
                archived={0:initial["runs"],**{r["t"]:r["runs"] for r in raw["forks"]}}
            for s in case["states"]:
                st=b.origin();base=bytes.fromhex(s["baseline_prefix"])
                for a in base:
                    st,kind,status=b.go(st,a);assert not kind and status=="RUNNING"
                p,f,h,t=st;assert (b.pos(p),f,h,t)==(s["position"],s["fuel"],s["health"],s["step"])
                assert [ds[p] for ds in near]==s["readings"]
                runs=s["actions"];assert str(s["selected"]) in runs
                assert set(map(int,runs))=={i for i,z in enumerate(b.edges[p]) if z!=p}
                totals["forks"]+=1;oldtype=0 if row["fuel"]<row["health"] else 1
                for ak,r in runs.items():
                    seq=bytes.fromhex(r["moves"]);a=int(ak);assert seq and seq[0]==a;cur=st;status="RUNNING";kind=None
                    for m in seq:
                        assert not kind and status=="RUNNING";cur,kind,status=b.go(cur,m)
                    ep,ef,eh,et=cur;assert kind or status!="RUNNING"
                    assert (r["kind"],r["position"],r["fuel"],r["health"],r["length"],r["post_status"])==(kind or status,b.pos(ep),ef,eh,len(seq),status)
                    totals["branches"]+=1;totals["first_contact_actions"]+=len(seq);types[r["kind"]]+=1;lengths.append(len(seq))
                    q=b.edges[p][a];assert r["nearest_gradient"]==[1+d[q]-d[p] for d in near]
                    if kind:
                        site=b.sites.index(ep);assert r["site"]==site and r["nonrenewed"]==(eh if kind=="F" else ef)
                        dist=1 if ep==q else 1+legs[site][q]
                        assert dist==r["oracle_same_site"] and r["length"]>=dist
                        excess.append(r["length"]-dist)
                        if indexed%109==0 and not checked and r["required"] is not None:
                            checked=True;need=r["required"];checks.append([row["name"],site,et%2,need])
                            for val,want in ((need,True),(need-1,False)):
                                start=(ep,100 if kind=="F" else val,val if kind=="F" else 100,et)
                                assert after_contact_possible(b,start)==want,(row["name"],site,need,val)
                    if archive:
                        rawrun=archived[t][ak];moves=bytes.fromhex(rawrun["actions"])
                        assert moves.startswith(seq) and sha256(moves).hexdigest()==r["full_action_sha256"]
                        replay=full_replay(b,base+moves);assert replay["outcome"]==rawrun["outcome"]==r["full_outcome"]
                        totals["complete_archived_trips"]+=1;totals["complete_archived_actions"]+=len(base)+len(moves)
                map_reversal=False;kindset={r["kind"] for r in runs.values()}
                compare["mixed_contact_forks"]+=len(kindset)>1
                compare["mixed_viability_forks"]+=len({r["viable"] for r in runs.values()})>1
                for a,c in combinations(runs.values(),2):
                    ga,gc=a["nearest_gradient"][oldtype],c["nearest_gradient"][oldtype]
                    if ga==gc:continue
                    if ga>gc:a,c=c,a
                    compare["gradient_ordered_pairs"]+=1
                    ac=a["site"]>=0;cc=c["site"]>=0;important=False
                    if not a["viable"] and c["viable"]:
                        compare["better_gradient_worse_viability"]+=1;important=True;map_reversal=True
                    if a["viable"] and not c["viable"]:compare["better_gradient_better_viability"]+=1
                    if not ac and cc:compare["better_gradient_no_contact_vs_contact"]+=1
                    if ac and not cc:compare["better_gradient_contact_vs_no_contact"]+=1
                    if a["kind"]!=c["kind"]:compare["different_actual_types"]+=1
                    if ac and cc and a["site"]==c["site"]:
                        compare["same_site_pairs"]+=1
                        compare["better_gradient_same_site_at_least_2_later"]+=a["length"]>=c["length"]+2
                        compare["better_gradient_same_site_at_least_2_earlier"]+=a["length"]+2<=c["length"]
                    if archive:
                        compare["better_gradient_terminal_loss"]+=a["full_outcome"]!="SUCCESS" and c["full_outcome"]=="SUCCESS"
                        compare["better_gradient_terminal_gain"]+=a["full_outcome"]=="SUCCESS" and c["full_outcome"]!="SUCCESS"
                    if important and len(examples)<40:
                        examples.append(dict(map=row["name"],geometry=row["geometry"],step=t,position=b.pos(p),stock=[f,h],
                            original_first="FR"[oldtype],better_gradient=a,worse_gradient=c))
                compare["forks_with_adverse_gradient_pair"]+=map_reversal
    for a in archive or []:a.close()
    def distribution(z):return dict(n=len(z),mean=float(np.mean(z)),p50=float(np.quantile(z,.5)),p90=float(np.quantile(z,.9)),p99=float(np.quantile(z,.99)),max=int(max(z)))
    put(HERE/(split+"-branch-audit.json"),dict(totals=totals,types=types,comparison=compare,examples=examples,
      full_cell_threshold_checks=checks,length=distribution(lengths),extra_over_same_site_oracle=distribution(excess),
      detour_at_least_4=sum(v>=4 for v in excess),detour_at_least_8=sum(v>=8 for v in excess)))
    print("audited",split,totals,flush=True)

if __name__=="__main__":
    for split in sys.argv[1:]:summarize_branches(split)
