"""Find and physically replay common probes before a pair of training maps becomes ambiguous."""
import argparse
from collections import deque
from functools import lru_cache
import json
from audit_twins import Board, Trip, continuation, variant, view
from audit_fuel_gradient import goal_dist
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put


def cases():
    rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    layouts=json.loads((SURVEY/"connected-witness-examples-full.json").read_bytes())
    for x in layouts["examples"]:
        row=json.loads(rows[x["index"]])
        yield f"connected-{x['index']}",[row,dict(row,grid=x["alternative"])],bytes.fromhex(x["prefix"])
    swaps=json.loads((SURVEY/"twin-conflicts-2400.json").read_bytes())
    for x in swaps["cases"]:
        if x["strict"]:
            row=json.loads(rows[x["index"]]); example=x["example"]
            yield (f"swap-{x['index']}-{x['t']}",[variant(row,s["version"]) for s in example["worlds"]],
                   bytes.fromhex(example["prefix"]))


def advance(b,state,a):
    n,p,f,h=state
    q=b.table[p][a]; n+=1
    f=100 if p!=q and b.tiles[q]=="F" else f-1
    h=100 if p!=q and b.tiles[q]=="R" else h-int(n%2==0)
    return n,q,f,h


class Pair:
    def __init__(self,rows):
        self.boards=[Board(r) for r in rows]
        a,b=self.boards
        assert (a.points,a.start,a.goal,a.width,a.height)==(b.points,b.start,b.goal,b.width,b.height)
        self.limit=8*a.width*a.height
        self.distance=[goal_dist(v) for v in self.boards]
        self.common={p for p in a.table.keys() & b.table.keys() if
                     a.windows[p]==b.windows[p] and all(a.lengths[key][p]==b.lengths[key][p] for key in "FR")}
        self.suffix=lru_cache(maxsize=None)(self._suffix)

    def possible(self,i,state):
        n,p,f,h=state;b=self.boards[i];g=self.distance[i][p]
        return (n<=self.limit if p==b.goal else
                min(f,h)>0 and n+g<=self.limit and f>=min(g,b.lengths["F"][p]) and
                2*h-n%2>=min(g,b.lengths["R"][p]))

    def _suffix(self,i,state):
        b=self.boards[i];n,p,f,h=state
        if p==b.goal:return b""
        if not self.possible(i,state):return None
        # Lower-bound ordering only. All eight actions can still be considered.
        for a in sorted(range(8),key=lambda a:self.distance[i][b.table[p][a]]):
            route=continuation(b,state,a)
            if route is not None:return bytes.fromhex(route)
        return None

    def search(self,start):
        front=deque([start]);parents={start:None};labels={}
        def prefix(s):
            actions=[]
            while parents[s] is not None:
                s,a=parents[s];actions.append(a)
            return bytes(reversed(actions))
        while front:
            state=front.popleft();n,p,f,h=state
            if p==self.boards[0].goal:
                return (prefix(state),[b"",b""]),"shared_exit",len(parents)
            if not all(self.possible(i,state) for i in (0,1)):continue
            if p not in self.common:
                routes=[self.suffix(i,state) for i in (0,1)]
                if None not in routes:return (prefix(state),routes),"distinguished",len(parents)
                continue
            accepted=labels.setdefault((p,n%2),[])
            if any(t<=n and a>=f and b>=h for t,a,b in accepted):continue
            accepted[:]=[(t,a,b) for t,a,b in accepted if not(n<=t and f>=a and h>=b)]
            accepted.append((n,f,h))
            for a in range(8):
                after=advance(self.boards[0],state,a)
                assert after==advance(self.boards[1],state,a)
                if after not in parents:
                    parents[after]=state,a;front.append(after)
        return None,"exhausted",len(parents)

    def verify(self,prior,result):
        probe,tails=result;trips=[Trip(b) for b in self.boards]
        for a in prior+probe:
            assert view(trips[0])==view(trips[1])
            assert trips[0].snapshot()==trips[1].snapshot()
            for t in trips:t.step(a)
        if any(t.status!="SUCCESS" for t in trips):
            assert view(trips[0])!=view(trips[1])
        for t,tail in zip(trips,tails):
            for a in tail:t.step(a)
            assert t.status=="SUCCESS"
        return dict(probe=probe.hex(),suffixes=[t.hex() for t in tails],steps=[t.n for t in trips])


def measure(item):
    name,rows,history=item
    directory=SURVEY/"paired-exploration";directory.mkdir(exist_ok=True)
    path=directory/(name+".json")
    if path.exists():return json.loads(path.read_bytes())
    pair=Pair(rows);a=pair.boards[0];state=0,a.start,rows[0]["fuel"],rows[0]["health"]
    states=[state]
    for m in history:
        assert state[1] in pair.common
        state=advance(a,state,m);assert state==advance(pair.boards[1],states[-1],m)
        states.append(state)
    assert state[1] in pair.common
    evaluated={}
    def check(t):
        if t not in evaluated:
            result,reason,size=pair.search(states[t])
            trace=pair.verify(history[:t],result) if result is not None else None
            evaluated[t]=dict(reason=reason,seen=size,trace=trace)
        return evaluated[t]["trace"] is not None
    initial=check(0);end=check(len(history))
    latest=None
    if initial:
        lo,hi=0,len(history)+1
        while lo+1<hi:
            center=(lo+hi)//2
            if check(center):lo=center
            else:hi=center
        latest=lo
    assert initial or not end
    out=dict(pair=name,history=history.hex(),from_start=initial,from_recorded_decision=end,
             latest_joint_prefix=latest,measured=evaluated)
    put(path,encode(out));print(name,initial,end,latest,len(history),flush=True)
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=1)
    args=p.parse_args();items=list(cases())
    if args.workers>1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as pool:results=list(pool.map(measure,items))
    else:results=list(map(measure,items))
    put(SURVEY/"paired-exploration-audit.json",encode(dict(results=results,plan=digest(HERE/"paired-exploration-plan.json"),
        physics=digest(HERE/"verify-wave4/review.py"),implementation=digest(HERE/"paired_exploration.py"))))
    print([(r["pair"],r["from_start"],r["latest_joint_prefix"]) for r in results],flush=True)


if __name__=="__main__":main()
