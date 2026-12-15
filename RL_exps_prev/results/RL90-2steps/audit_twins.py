"""Check identical observations and verify examples by search including collisions and parity."""
import argparse
from collections import Counter,deque
import heapq
import itertools
import json
import sys
from zipfile import ZipFile,ZIP_DEFLATED
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def variant(row,version):
    if "opened" not in version:return row
    raw=list("".join(row["grid"]));w=len(row["grid"][0])
    assert raw[version["opened"]]=="#" and raw[version["closed"]]=="."
    raw[version["opened"]]=".";raw[version["closed"]]="#"
    return dict(row,grid=["".join(raw[i:i+w]) for i in range(0,len(raw),w)])


def view(trip):
    b=trip.b
    return (trip.p,trip.f,trip.h,tuple(b.windows[trip.p]),b.lengths["F"][trip.p],b.lengths["R"][trip.p])


def continuation(board,start,first,allow_wait=True):
    goal={board.goal:0};queue=deque([board.goal])
    while queue:
        p=queue.popleft()
        for v in board.table[p]:
            if v not in goal:goal[v]=goal[p]+1;queue.append(v)
    def move(st,a):
        t,p,f,h=st;q=board.table[p][a];t+=1;f-=1;h-=int(t%2==0)
        if q!=p and board.tiles[q]=="F":f=100
        if q!=p and board.tiles[q]=="R":h=100
        return t,q,f,h
    root=move(start,first);work=[(root[0]+goal[root[1]],root)]
    parents={root:(None,first)};seen={}
    while work:
        _,state=heapq.heappop(work);n,p,f,h=state
        if p==board.goal:
            ms=[]
            while state is not None:
                state,a=parents[state];ms.append(a)
            return bytes(reversed(ms)).hex()
        if min(f,h)<=0 or n+goal[p]>8*board.width*board.height:continue
        if f<min(goal[p],board.lengths["F"][p]) or 2*h-n%2<min(goal[p],board.lengths["R"][p]):continue
        labels=seen.setdefault((p,n%2),[])
        if any(time<=n and fuel>=f and health>=h for time,fuel,health in labels):continue
        labels[:]=[(time,fuel,health) for time,fuel,health in labels if not(n<=time and f>=fuel and h>=health)]
        labels.append((n,f,h))
        for a in range(8):
            if not allow_wait and board.table[p][a]==p:continue
            other=move((n,p,f,h),a)
            if other not in parents:
                parents[other]=((n,p,f,h),a);heapq.heappush(work,(other[0]+goal[other[1]],other))
    return None


def verify_example(row,frame,left,right):
    routes=[]
    for version in (left,right):
        trip=Trip(Board(variant(row,version)));base=Trip(Board(row))
        for a in bytes.fromhex(frame["prefix"]):
            assert view(trip)==view(base);trip.step(a);base.step(a)
        assert view(trip)==view(base)
        start=trip.n,trip.p,trip.f,trip.h
        found={a:route for a in range(8) if (route:=continuation(trip.b,start,a)) is not None}
        legal={a for a,p in enumerate(trip.b.table[trip.p]) if p!=trip.p}
        lo=sum(1<<a for a in set(found)&legal)
        assert (lo & version["safe"])==version["safe"]
        if lo!=version["safe"]:
            moving=sum(1<<a for a in legal if continuation(trip.b,start,a,False) is not None)
            assert moving==version["safe"],(moving,version,frame["t"])
        for a,seq in found.items():
            replay=Trip(trip.b)
            for m in bytes.fromhex(frame["prefix"]+seq):replay.step(m)
            assert replay.status=="SUCCESS"
        routes.append(dict(version=version,safe_including_collisions=sum(1<<a for a in found),
                           extra_legal_moves_enabled_by_wait=lo & ~version["safe"],suffix=found))
    return dict(geometry=row["geometry"],prefix=frame["prefix"],worlds=routes)


def main(n):
    data=SURVEY/"twin-observations";raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    counts=Counter();examples=[];ordinary=[];files=[]
    for i in range(n):
        row=json.loads(raw[i]);p=data/f"{i:05}.json";record=json.loads(p.read_bytes())
        files.extend((p,p.with_suffix(".npz")));assert row["geometry"]==record["geometry"]
        counts["maps"]+=1;counts["with_frames"]+=bool(record["frames"])
        for frame in record["frames"]:
            group=[frame["base"],*frame["variants"]];counts["frames"]+=1
            prefix=bytes.fromhex(frame["prefix"]);base=Trip(Board(row));log=[]
            for a in prefix:log.append(view(base));base.step(a)
            log.append(view(base))
            for ver in frame["variants"]:
                alt=Trip(Board(variant(row,ver)))
                for j,a in enumerate(prefix):
                    assert view(alt)==log[j];alt.step(a)
                assert view(alt)==log[-1]
                counts["identical_observations"]+=len(log);counts["alternatives"]+=1
                counts["changed_viability"]+=ver["safe"]!=group[0]["safe"]
                counts["changed_shortest"]+=ver["best"]!=group[0]["best"]
            for tag,subset in (("first-eight", [v for v in group if not v.get("enriched")]),("all",group)):
                possible=[v for v in subset if v["safe"]]
                if len(possible)<2:continue
                common=255
                for v in possible:common &= v["safe"]
                counts[tag+"_no_shared_viable"]+=common==0
                disjoint=next(((a,b) for a,b in itertools.combinations(possible,2) if not a["safe"]&b["safe"]),None)
                counts[tag+"_opposite_pair"]+=bool(disjoint)
                if tag=="all" and disjoint and len(examples)<8:
                    examples.append(verify_example(row,frame,*disjoint))
                elif tag=="all" and len(ordinary)<3:
                    pair=next(((a,b) for a,b in itertools.combinations(possible,2) if a["safe"]!=b["safe"]),None)
                    if pair:ordinary.append(verify_example(row,frame,*pair))
    archive=HERE/f"twin-observations-{n}.zip"
    if not archive.exists():
        tmp=archive.with_suffix(".building")
        with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=4) as z:
            for path in files:z.write(path,path.name)
        tmp.replace(archive)
    with ZipFile(archive) as z:assert len(z.namelist())==len(files) and all(z.read(p.name)==p.read_bytes() for p in files)
    put(SURVEY/f"twin-audit-{n}.json",encode(dict(counts=counts,counterexamples=examples,other_examples=ordinary,
        archive=digest(archive),independent=digest(HERE/"verify-wave4/review.py"))))
    print(counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("maps",type=int);main(p.parse_args().maps)
