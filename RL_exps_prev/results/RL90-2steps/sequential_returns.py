"""Counterfactual physical trip trees for up to three public action proposals, with real terminal reward."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import sys
from prepare_wave3 import HERE,ROOT,SURVEY,encode,put,digest
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from grouped_search import clone
from global_atlas import parent
from capacity_causal import candidate


@lru_cache(1)
def task_inputs():
    import torch
    torch.set_num_threads(1)
    return (ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()


def collect(index):
    folder=SURVEY/"sequential-return-data";folder.mkdir(exist_ok=True);file=folder/f"{index:05}.json"
    if file.is_file():return
    row=json.loads(task_inputs()[index]);original=json.loads((SURVEY/"router-trips"/(row["name"]+".0.json")).read_bytes())
    baseline=bytes.fromhex(original["actions"]);nodes={};leaves={}
    def walk(env,pair,actions,visited,picks):
        while env.status==Status.RUNNING:
            early=len(picks)<3 and env.steps<128 and not(env.refuels and env.repairs)
            if not early and "1" not in picks:
                assert actions==baseline[:len(actions)]
                leaves[picks]={k:original[k] for k in ("actions","steps","outcome","repairs","refuels")}
                return
            v=env.view;own=baseline[env.steps] if "1" not in picks else int(parent().adjust(v,pair).argmax())
            proposal=candidate(v,pair,own) if early and v.position not in visited else None
            next_pair=v.fuel_distance,v.repair_distance
            if proposal is None:
                env.step(MOVES[own]);actions.append(own);pair=next_pair;continue
            assert own==int(parent().adjust(v,pair).argmax())
            alt,gap,features=proposal;assert alt!=own
            nodes[picks]=dict(t=env.steps,p=v.position,own=own,alternate=alt,gap=gap,x=features.tolist(),
                              before=[v.fuel,v.health,*pair],service=[env.refuels,env.repairs])
            scanned=visited|{v.position}
            child=clone(env);child.step(MOVES[alt]);other=actions.copy();other.append(alt)
            walk(child,next_pair,other,scanned,picks+"1")
            env.step(MOVES[own]);actions.append(own)
            walk(env,next_pair,actions,scanned,picks+"0")
            return
        leaves[picks]=dict(actions=actions.hex(),outcome=env.status.name,steps=env.steps,repairs=env.repairs,refuels=env.refuels)
    walk(env_for(row),(None,None),bytearray(),set(),"")
    assert len(nodes)+1==len(leaves) and len(leaves)<=8
    ref=next(v for key,v in leaves.items() if "1" not in key)
    assert ref["actions"]==original["actions"] and ref["outcome"]==original["outcome"]
    put(file,encode(dict(index=index,geometry=row["geometry"],nodes=nodes,leaves=leaves)))


def metrics(n):
    from audit_fuel_gradient import Board,Trip
    src=task_inputs();stats=Counter();stages={};case_ids={k:[] for k in range(4)};files=[]
    for i in range(n):
        file=SURVEY/"sequential-return-data"/f"{i:05}.json";files.append(file)
        r=json.loads(file.read_bytes());row=json.loads(src[i]);b=Board(row);assert row["geometry"]==r["geometry"]
        won=set();outcomes=[]
        for key,leaf in r["leaves"].items():
            trip=Trip(b);log=bytes.fromhex(leaf["actions"])
            for t,a in enumerate(log):
                trip.step(a)
            assert trip.verdict()["outcome"]==leaf["outcome"] and (trip.n,trip.services["F"],trip.services["R"])==(
                leaf["steps"],leaf["refuels"],leaf["repairs"])
            for depth,bit in enumerate(key):
                node=r["nodes"][key[:depth]];assert log[node["t"]]==(node["own"] if bit=="0" else node["alternate"])
            success=trip.status=="SUCCESS";outcomes.append(success)
            if success:won.add(key.count("1"))
            stats.update(leaves=1,physical_actions=trip.n)
        before=0 in won
        stats.update(maps=1,nodes=len(r["nodes"]),parent=int(before),any_rescue=int(bool(won) and not before),any_loss=int(before and not all(outcomes)))
        if won:case_ids[min(won)].append(i)
        for path,node in r["nodes"].items():
            q1=[];qmax=[]
            for a in "01":
                pref=path+a;k=next(k for k in r["leaves"] if k.startswith(pref) and "1" not in k[len(pref):])
                q1.append(r["leaves"][k]["outcome"]=="SUCCESS")
                qmax.append(any(v["outcome"]=="SUCCESS" for k,v in r["leaves"].items() if k.startswith(pref)))
            d1=int(q1[1])-int(q1[0]);dm=int(qmax[1])-int(qmax[0])
            s=stages.setdefault(str(len(path)),Counter());s.update(nodes=1,changed_credit=int(dm!=d1),single_gain=int(d1>0),
                single_loss=int(d1<0),deep_gain=int(dm>0),deep_loss=int(dm<0))
    allow=stats["any_rescue"]>=8 and len(case_ids[2])+len(case_ids[3])>=2
    from pack_selection_runs import archive
    archive(f"sequential-returns-{n}",files)
    out=dict(stats=stats,by_depth=stages,minimum_interventions={str(k):v for k,v in case_ids.items()},
             extend=allow,plan=digest(HERE/"sequential-returns-plan.json"),archive=digest(HERE/f"sequential-returns-{n}.zip"))
    put(SURVEY/f"sequential-returns-{n}.json",encode(out));print(stats,stages,[len(v) for v in case_ids.values()],allow,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("count",type=int,choices=(800,1600));p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if args.count==1600:assert json.loads((SURVEY/"sequential-returns-800.json").read_bytes())["extend"]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(collect,range(args.count),chunksize=4)):
            if j%200==199:print(j+1,flush=True)
    metrics(args.count)
