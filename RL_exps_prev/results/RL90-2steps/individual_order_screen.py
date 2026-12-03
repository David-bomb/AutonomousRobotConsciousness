"""Preserve each named first-service hypothesis and test actual first-contact directions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from audit_fuel_gradient import Board,Trip
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from service_order_bound import board


def station_mask(prepared,p,q,prev,now,old,fuel,health):
    _,tiles,legs=prepared
    if q!=p and tiles[q]==66:return 15
    out=0
    for kind,group in enumerate(legs):
        for j,(site,dist,second) in enumerate(group):
            if q!=p and tiles[q] in b"FR" and q!=site:continue
            lower=max(1+dist[q],now[kind],1+old[kind] if prev==q and old[kind] is not None else 0)
            limit=2*health if kind else fuel
            next_limit=fuel if kind else 2*health
            if lower<=limit and lower+second<=next_limit:out|=1<<(2*kind+j)
    return out


def collect(i):
    folder=SURVEY/"individual-order";folder.mkdir(exist_ok=True);path=folder/f"{i:05}.json"
    if path.exists():return
    row=json.loads(source()[i]);b=Board(row)
    base=json.loads((SURVEY/"late-opportunity-data"/path.name).read_bytes())
    screen=json.loads((SURVEY/"service-order-screen"/path.name).read_bytes())
    assert base["geometry"]==screen["geometry"]==row["geometry"]
    truth=board(b.tiles.encode(),b.width,b.height,b.goal)
    sites=b.points["F"]+b.points["R"];t=Trip(b);future=[]
    actions=bytes.fromhex(base["base"]["actions"])
    for a in actions:
        p=t.p;t.step(a)
        if p!=t.p and b.tiles[t.p] in "FRB":future.append((t.n-1,t.p))
    j=0;t=Trip(b);old=(None,None);prev=t.p;support=[]
    for state,own in zip(screen["states"],actions):
        t.snapshot();p=t.p;moves=b.table[p];now=b.lengths["F"][p],b.lengths["R"][p]
        public=board(bytes(t.memory),b.width,b.height,b.goal)
        masks=[station_mask(public,p,q,prev,now,old,t.f,t.h) for q in moves]
        real=[station_mask(truth,p,q,prev,now,old,t.f,t.h) for q in moves]
        assert all((a&z)==z for a,z in zip(masks,real))
        assert [int(bool(z&3))+2*bool(z&12) for z in masks]==state["public"]
        while j<len(future) and future[j][0]<t.n:j+=1
        if state["observed"]:
            assert real[own] & (1<<sites.index(future[j][1]))
        z=0
        for k,value in enumerate(masks):
            if moves[k]!=p:z|=value
        if state["live"] and state["fork"] and 0<=state["slack"]<=8:
            entry=dict(step=t.n,own=own,union=z,public=masks,real=real,at_loss=state["first_loss"])
            if z.bit_count()==1:
                target=z.bit_length()-1
                site,field,_=truth[2][target//2][target%2];assert site==sites[target]
                nearest=b.lengths["FR"[target//2]];base_distance=field[p]
                named=[q!=p and (q==site or b.tiles[q] not in "FRB") and field[q]==base_distance-1 for q in moves]
                gauge=[nearest[q]==nearest[p]-1 for q in moves]
                entry.update(named=named,gauge=gauge,physical_named_distance=base_distance,
                             physical_nearest_distance=nearest[p],target=site)
            support.append(entry)
        old=now;prev=p;t.step(own)
    put(path,encode(dict(geometry=row["geometry"],states=len(screen["states"]),success=screen["success"],forks=support)))


def summarize():
    files=sorted((SURVEY/"individual-order").glob("*.json"));assert len(files)==600
    groups={True:Counter(),False:Counter()}
    for f in files:
        r=json.loads(f.read_bytes());g=groups[r["success"]];g["maps"]+=1;g["actions_checked"]+=8*r["states"];hit=set()
        for s in r["forks"]:
            z=s["union"];keys=[]
            if z.bit_count()==1:
                keys.append("one_site")
                if any(s["named"]) and s["gauge"]!=s["named"]:
                    keys.append("changes_descent")
                    if not s["named"][s["own"]]:keys.append("changed_and_W9_misses")
            elif z&3 and z&12 and ((z&3).bit_count()==1 or (z&12).bit_count()==1):keys.append("partial_identity")
            for k in keys:
                g[k+"_forks"]+=1;hit.add(k)
                if s["at_loss"]:g[k+"_at_loss"]+=1
        for k in hit:g[k+"_maps"]+=1
    from pack_selection_runs import archive
    archive("individual-order",files)
    out=dict(success=groups[True],failure=groups[False],proceed=groups[False]["changes_descent_maps"]>=4,
             plan=digest(HERE/"individual-order-plan.json"),archive=digest(HERE/"individual-order.zip"))
    put(SURVEY/"individual-order.json",encode(out));print(out,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        for j,_ in enumerate(pool.map(collect,range(600),chunksize=5)):
            if j%200==199:print(j+1,flush=True)
    summarize()
