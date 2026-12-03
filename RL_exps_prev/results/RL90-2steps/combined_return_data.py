"""One changed real action, ordinary W9 continuation, and an independent physical replay."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import sys
from audit_fuel_gradient import Board,Trip
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def collect(i):
    dest=SURVEY/"combined-return-data";dest.mkdir(exist_ok=True);path=dest/f"{i:05}.json"
    if path.exists():return
    sys.path.insert(0,str(SURVEY))
    from clone_wave4 import env_for,MOVES,Status
    from global_atlas import parent
    from grouped_search import clone
    from combined_action import candidate
    row=json.loads(source()[i]);e=env_for(row);board=Board(row);base=Trip(board)
    tree=json.loads((SURVEY/"sequential-return-data"/path.name).read_bytes())
    assert tree["geometry"]==row["geometry"]
    leaf=next(v for k,v in tree["leaves"].items() if "1" not in k)
    seq=bytes.fromhex(leaf["actions"]);pair=(None,None);seen=set();branches=[]
    for t,own in enumerate(seq):
        if e.refuels or e.repairs or len(seen)>=3:break
        v=e.view;proposal=candidate(v,pair) if v.position not in seen else None
        before=(v.fuel_distance,v.repair_distance)
        if proposal:
            a,original,x,strong=proposal;assert original==own and a!=own
            seen.add(v.position);other=clone(e);p=before;other.step(MOVES[a]);suffix=bytearray([a])
            fdelta=int(other.view.fuel_distance)-v.fuel_distance
            while other.status==Status.RUNNING:
                nxt=other.view;move=int(parent().adjust(nxt,p).argmax());p=(nxt.fuel_distance,nxt.repair_distance)
                suffix.append(move);other.step(MOVES[move])
            trip=Trip(board)
            for move in seq[:t]+suffix:trip.step(move)
            verdict=trip.verdict()
            assert (trip.status,trip.n,trip.services["F"],trip.services["R"])==(other.status.name,other.steps,other.refuels,other.repairs)
            branches.append(dict(step=t,own=own,action=a,x=x.tolist(),strong=strong,alternative_df=fdelta,
                                 suffix=suffix.hex(),outcome=trip.status,steps=trip.n))
        e.step(MOVES[own]);base.step(own);pair=before
        if proposal:branches[-1]["ordinary_df"]=e.view.fuel_distance-v.fuel_distance
    for move in seq[base.n:]:base.step(move)
    assert (base.status,base.n,base.services["F"],base.services["R"])==(leaf["outcome"],leaf["steps"],leaf["refuels"],leaf["repairs"])
    put(path,encode(dict(index=i,geometry=row["geometry"],tier=row["tier"],baseline=base.status,branches=branches,
                         baseline_actions=seq.hex(),baseline_steps=base.n)))


def summarize():
    from pack_selection_runs import archive
    files=sorted((SURVEY/"combined-return-data").glob("*.json"));assert len(files)==1600
    allcounts=Counter();kinds={};maps=set()
    for p in files:
        r=json.loads(p.read_bytes());assert r["geometry"] not in maps;maps.add(r["geometry"])
        good=r["baseline"]=="SUCCESS";signs=set()
        for b in r["branches"]:
            diff=int(b["outcome"]=="SUCCESS")-int(good);signs.add(diff)
            c=kinds.setdefault("original" if b["strong"] else "expanded",Counter())
            c.update(branches=1,rescued=int(diff>0),lost=int(diff<0),independent_steps=b["steps"])
        allcounts.update(geometries=1,with_proposal=int(bool(signs)),win_maps=int(1 in signs),loss_maps=int(-1 in signs),
                         w9=int(good),independent_steps=r["baseline_steps"])
    archive("combined-return-physical",files)
    record=dict(counts=allcounts,methods=kinds,fit=min(allcounts["win_maps"],allcounts["loss_maps"])>=12,
                archive=digest(HERE/"combined-return-physical.zip"),model=digest(SURVEY/"combined_action.py"))
    put(SURVEY/"combined-return-data.json",encode(record));print(record,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=2);args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(collect,range(1600),chunksize=2)):
            if i%100==99:print(i+1,flush=True)
    summarize()
