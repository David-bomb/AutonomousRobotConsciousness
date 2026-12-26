"""Independent wall/resource replay and paired outcomes. Teacher measurements run after freeze."""
from collections import Counter
import ctypes as ct
import gzip
import json
from pathlib import Path
import zipfile
import numpy as np
from banks import HERE,put,rows,sha

MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
native=ct.CDLL(str(HERE/"margin_teacher.dll"))
native.setup.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]
native.labels.argtypes=native.finish.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int16)]


def board(row):
    grid=row["grid"];h=len(grid);w=len(grid[0]);cells="".join(grid)
    def road(x,y):return 0<=x<w and 0<=y<h and grid[y][x]!="#"
    e={}
    for p,c in enumerate(cells):
        y,x=divmod(p,w)
        if c!="#":
            e[p]=[p+dx+w*dy if road(x+dx,y+dy) and (not(dx and dy) or road(x+dx,y) and road(x,y+dy))
                    else p for dx,dy in MOVES]
    assert native.setup(cells.encode(),w,h)==0
    return cells,w,e


def replay(row,b,r):
    cells,w,e=b;p=cells.index("A");fuel=row["fuel"];hp=row["health"]
    visits=Counter();first={};history=[];outcome="RUNNING"
    for n,action in enumerate(bytes.fromhex(r["actions"]),1):
        assert outcome=="RUNNING"
        history.append((p,fuel,hp,n-1))
        q=e[p][action]
        fuel-=1;hp-=int(n%2==0)
        c=cells[q]
        if q!=p and c in "FR":
            visits[c]+=1
            if c=="F":fuel=100
            else:hp=100
            y,x=divmod(q,w)
            first.setdefault(c,dict(step=n,fuel=fuel,health=hp,position=[x,y]))
        p=q
        outcome=("SUCCESS" if c=="B" else "EMPTY" if fuel==0 else "BROKEN" if hp==0 else
                 "LIMIT" if n==8*len(cells) else "RUNNING")
    y,x=divmod(p,w)
    assert outcome!="RUNNING" and (len(history),outcome,first,[x,y,fuel,hp],visits["F"],visits["R"])==(
        r["steps"],r["outcome"],r["first"],r["terminal"],r["refuels"],r["repairs"])
    return history


def option(state,old,new,board):
    labels=np.empty((8,5,4),np.int16);length=np.empty((8,5),np.int16)
    native.labels(*state,labels);native.finish(*state,length)
    assert np.array_equal(labels[:,:,1]>=0,length<9999)
    def compact(a):
        pre=labels[a,:,1];post=labels[a,:,2]
        cells,w,edges=board;p,f,h,step=state;q=edges[p][a];c=cells[q]
        f=100 if q!=p and c=="F" else f-1
        h=100 if q!=p and c=="R" else h-int((step+1)%2==0)
        next_steps=0
        if c!="B" and min(f,h)>0:
            second=np.empty((8,5,4),np.int16);native.labels(q,f,h,step+1,second)
            next_steps=int((second[:,:,1]>=0).any(1).sum())
        return dict(action=a,concrete_sites=["F0","F1","R0","R1","B"],pre_even_moves=[int(x)*2 if x>=0 else None for x in pre],
               post_even_moves=[int(x)*2 if x>=0 else None for x in post],shortest_complete=[
                   int(x) if x<9999 else None for x in length[a]],feasible_sites=int((pre>=0).sum()),
               surplus_nonrenewed_ticks=[int(x) if x>=0 else None for x in labels[a,:,3]],
               viable=bool((pre>=0).any()),viable_second_moves=next_steps,immediate_finish=c=="B",
               pre2=int((pre>=1).sum()),pre4=int((pre>=2).sum()),
               post2=int((post[:4]>=1).sum()),post4=int((post[:4]>=2).sum()),
               shortest=int(length[a].min()) if length[a].min()<9999 else None)
    return compact(old),compact(new)


def first(r):
    return min(r["first"],key=lambda k:r["first"][k]["step"],default="none")


def pair(base,new):
    a=base["outcome"]=="SUCCESS";b=new["outcome"]=="SUCCESS"
    return "gain" if b and not a else "loss" if a and not b else "both_success" if b else "both_failure"


def arrival(board,trip):
    kind=first(trip)
    if kind=="none":return None
    cells,w,_=board;item=trip["first"][kind];x,y=item["position"];p=y*w+x
    site=[i for marker in "FR" for i,c in enumerate(cells) if c==marker].index(p)
    needed=np.empty((4,2),np.int16);native.requirements.argtypes=[np.ctypeslib.ndpointer(np.int16)];native.requirements(needed)
    threshold=int(needed[site,item["step"]%2])
    residual=item["health"] if kind=="F" else item["fuel"]
    robust=[]
    for debit in (0,2,4):
        f=item["fuel"]-debit;hp=item["health"]-debit//2;cost=np.empty((8,5),np.int16)
        native.finish(p,f,hp,item["step"]+debit,cost)
        robust.append(bool((cost<9999).any()))
    assert robust[0]==(residual>=threshold)
    return dict(site=kind+str(site%2),stock=int(residual),required=threshold if threshold<9999 else None,
                surplus=residual-threshold if threshold<9999 else None,post_debit_feasible=robust)


def summary(split,maps,raw,winner):
    records={};details=[];groups={};physical_actions=0;post=0;arrivals=[]
    refs=("wave4","fuel-strict")
    for m in maps:
        row=json.loads(raw[split+"/"+m["name"]+".json"])
        assert row["geometry"]==m["geometry"] and row["tier"]==m["tier"]
        b=board(m);arms=row["arms"];hist={}
        for name,trip in arms.items():
            hist[name]=replay(m,b,trip)
            physical_actions+=trip["steps"]
            record=records.setdefault(name,dict(outcomes=Counter(),tier_wins=Counter(),first=Counter(),gains_vs_fuel=0,losses_vs_fuel=0))
            record["outcomes"][trip["outcome"]]+=1
            record["tier_wins"][m["tier"]]+=int(trip["outcome"]=="SUCCESS")
            record["first"][first(trip)]+=1
            tag=pair(arms["fuel-strict"],trip)
            record["gains_vs_fuel"]+=int(tag=="gain");record["losses_vs_fuel"]+=int(tag=="loss")
            if name in ("wave4","fuel-strict",winner):
                reached=arrival(b,trip)
                if reached is not None:arrivals.append(dict(name=m["name"],arm=name,outcome=trip["outcome"],**reached))
        cand=arms[winner]
        post+=cand["post_score_equality"]
        for name in refs:
            base=arms[name];tag=pair(base,cand)
            g=groups.setdefault(name,dict(pairs=Counter(),changes=0,first_events=Counter(),
                                     margin_changes={k:Counter() for k in ("feasible_sites","viable_second_moves","pre2","pre4","post2","post4","shortest","viable")}))
            g["pairs"][tag]+=1;g["first_events"][first(base)+"/"+first(cand)+"/"+tag]+=1
            old=bytes.fromhex(base["actions"]);new=bytes.fromhex(cand["actions"])
            idx=next((i for i,(a,c) in enumerate(zip(old,new)) if a!=c),None)
            if idx is None:
                assert old==new and base["outcome"]==cand["outcome"]
                continue
            g["changes"]+=1
            assert hist[name][idx]==hist[winner][idx]
            x,y=option(hist[name][idx],old[idx],new[idx],b)
            item=dict(name=m["name"],geometry=m["geometry"],reference=name,index=idx,physical_state=hist[name][idx],
                   pair=tag,reference_result=base["outcome"],candidate_result=cand["outcome"],reference_first=first(base),
                   candidate_first=first(cand),old=x,new=y)
            details.append(item)
            for k,c in g["margin_changes"].items():
                if k=="viable_second_moves" and (x["immediate_finish"] or y["immediate_finish"]):
                    c["immediate_finish"]+=1
                    continue
                aa,bb=x[k],y[k]
                if k=="shortest":aa=10000 if aa is None else aa;bb=10000 if bb is None else bb;aa,bb=-aa,-bb
                c["better" if bb>aa else "worse" if bb<aa else "same"]+=1
    return dict(maps=len(maps),episodes=len(maps)*len(records),actions=physical_actions,after_service_equality=post,
                arms=records,paired=groups,divergences=details,arrivals=arrivals)


def archived_episodes():
    published=HERE/"physical-episodes.zip"
    if published.exists():
        with zipfile.ZipFile(published) as z:return {n:z.read(n) for n in z.namelist()}
    files={p.relative_to(HERE).as_posix():p.read_bytes() for key in ("pick","hold-1","hold-2") for p in (HERE/key).glob("*.json")}
    assert len(files)==300
    with zipfile.ZipFile(published.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        for key,data in sorted(files.items()):
            record=zipfile.ZipInfo(key,(2026,1,1,0,0,0));record.compress_type=zipfile.ZIP_DEFLATED;z.writestr(record,data)
    published.with_suffix(".tmp").rename(published)
    return files


def main():
    frozen=json.loads((HERE/"freeze.json").read_bytes());winner=frozen["winner"]
    data=archived_episodes()
    stats={k:summary(k,rows(k),data,winner) for k in ("pick","hold-1","hold-2")}
    put(HERE/"results.json",dict(winner=winner,sha256=sha(HERE/"seal.json"),episodes_sha256=sha(HERE/"physical-episodes.zip"),splits=stats))
    for k,r in stats.items():print(k,{a:r["arms"][a]["outcomes"]["SUCCESS"] for a in ("wave4","fuel-strict",winner)},
            {a:dict(v["pairs"]) for a,v in r["paired"].items()},r["actions"])


if __name__=="__main__":
    main()
