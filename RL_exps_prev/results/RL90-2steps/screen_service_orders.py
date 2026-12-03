"""Check public first-service order exclusions against real physical trajectories and full terrain."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from audit_fuel_gradient import Board,Trip
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from service_order_bound import board,orders


def collect(i):
    folder=SURVEY/"service-order-screen";folder.mkdir(exist_ok=True);path=folder/f"{i:05}.json"
    if path.exists():return
    row=json.loads(source()[i]);base=json.loads((SURVEY/"late-opportunity-data"/path.name).read_bytes())
    assert row["geometry"]==base["geometry"]
    b=Board(row);actions=bytes.fromhex(base["base"]["actions"]);truth=board(b.tiles.encode(),b.width,b.height,b.goal)
    future=[];t=Trip(b)
    for a in actions:
        p=t.p;t.step(a)
        if p!=t.p and b.tiles[t.p] in "FRB":future.append((t.n-1,b.tiles[t.p]))
    assert t.status==base["base"]["outcome"]
    success=t.status=="SUCCESS";t=Trip(b);prev=t.p;old=None,None;records=[];j=0
    for a in actions:
        if t.services["F"]:break
        t.snapshot();p=t.p;now=b.lengths["F"][p],b.lengths["R"][p]
        visible=board(bytes(t.memory),b.width,b.height,b.goal)
        moves=b.table[p]
        pub=[orders(visible,p,q,prev,now,old,t.f,t.h) for q in moves]
        real=[orders(truth,p,q,prev,now,old,t.f,t.h) for q in moves]
        assert all((x&y)==y for x,y in zip(pub,real))
        while j<len(future) and future[j][0]<t.n:j+=1
        observed=0
        if j<len(future):
            s=future[j][1]
            if s=="F" and any(k in "RB" for _,k in future[j+1:]):observed=1
            if s=="R" and any(k=="F" for _,k in future[j+1:]):observed=2
        if success:assert observed in (1,2)
        if observed:assert real[a]&observed,(i,t.n,p,old,now,observed,real[a])
        legal=[q!=p for q in moves]
        union=0
        for k,value in enumerate(pub):
            if legal[k]:union|=value
        cutoff=base["first_irreversible"]
        alive=cutoff is None or t.n<=cutoff
        records.append(dict(step=t.n,selected=a,public=pub,full=real,observed=observed,live=alive,
                            first_loss=cutoff==t.n,fork=sum(legal)>1,legal=legal,slack=t.f-now[0],union=union))
        prev=p;old=now;t.step(a)
    put(path,encode(dict(geometry=row["geometry"],success=success,states=records)))


def summarize():
    files=sorted((SURVEY/"service-order-screen").glob("*.json"));assert len(files)==600
    scores={True:Counter(),False:Counter()}
    for file in files:
        r=json.loads(file.read_bytes());tot=scores[r["success"]];tot["maps"]+=1;hit=set()
        for state in r["states"]:
            tot["states"]+=1
            tot["independently_checked_actions"]+=8
            if state["observed"]:tot["observed_complete_order"]+=1
            if not state["live"] or not state["fork"]:continue
            u=state["union"];own=state["selected"]
            tags=[]
            if not state["public"][own] and u:tags.append("hard_correction")
            if u in (1,2) and 0<=state["slack"]<=8:
                tags.append("sole_order");tags.append("F_first" if u==1 else "R_first")
            for tag in tags:
                hit.add(tag);tot[tag+"_states"]+=1
                if state["first_loss"]:tot[tag+"_at_loss"]+=1
        for tag in hit:tot[tag+"_maps"]+=1
    from pack_selection_runs import archive
    archive("service-order-screen",files)
    out=dict(success=scores[True],failure=scores[False],hard_policy=scores[False]["hard_correction_maps"]>=4,
             conditional_policy=scores[False]["sole_order_maps"]>=15,archive=digest(HERE/"service-order-screen.zip"),
             plan=digest(HERE/"service-order-bound-plan.json"))
    put(SURVEY/"service-order-screen.json",encode(out));print(out,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        for j,_ in enumerate(pool.map(collect,range(600),chunksize=4)):
            if j%200==199:print(j+1,flush=True)
    summarize()
