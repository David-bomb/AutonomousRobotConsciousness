"""Measure the terminal effect of early privileged probes with ordinary W9 driving afterwards."""
from collections import Counter
import json
import sys
from paired_exploration import cases
from audit_twins import Board,Trip
from prepare_wave3 import HERE,SURVEY,encode,put,digest
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for, MOVES
from global_atlas import parent
from maze.environment import Status
import torch


def drive(row,prior):
    env=env_for(row);last=None,None;actions=bytearray();b=Board(row);trip=Trip(b)
    while env.status==Status.RUNNING:
        v=env.view
        a=prior[env.steps] if env.steps<len(prior) else int(parent().adjust(v,last).argmax())
        actions.append(a);last=v.fuel_distance,v.repair_distance
        env.step(MOVES[a]);trip.step(a)
        assert (env.status.name,env.steps,env.fuel,env.health)==(trip.status,trip.n,trip.f,trip.h)
    assert len(prior)<=len(actions)
    return dict(outcome=trip.status,actions=actions.hex())


def main():
    torch.set_num_threads(1)
    source=SURVEY/"paired-exploration-audit.json"
    results={r["pair"]:r for r in json.loads(source.read_bytes())["results"]}
    folder=SURVEY/"paired-probe-returns";folder.mkdir(exist_ok=True)
    totals={};physical=0;rows=[]
    for name,worlds,history in cases():
        r=results[name]
        if not r["from_start"]:continue
        file=folder/(name+".json")
        if not file.exists():
            arms={}
            for t in sorted({0,r["latest_joint_prefix"]}):
                trace=r["measured"][str(t)]["trace"];probe=bytes.fromhex(trace["probe"])
                priors={k:history[:t]+seq for k,seq in (("w9",b""),("single",probe[:1]),("probe",probe))}
                for i,world in enumerate(worlds):
                    cache={}
                    for key,prior in priors.items():
                        if prior not in cache:cache[prior]=drive(world,prior)
                        arms[f"{t}/{i}/{key}"]=cache[prior]
            put(file,encode(arms))
        arms=json.loads(file.read_bytes());local_counter={}
        for label,t in (("start",0),("latest",r["latest_joint_prefix"])):
            group="generator" if name.startswith("connected") else "wall-swap"
            for arm in ("w9","single","probe"):
                key="/".join((group,label,arm));c=totals.setdefault(key,Counter());pair_wins=0
                for i in range(2):
                    before=arms[f"{t}/{i}/w9"]["outcome"]=="SUCCESS"
                    after=arms[f"{t}/{i}/{arm}"]["outcome"]=="SUCCESS"
                    pair_wins+=after;c.update(trips=1,success=int(after),gain=int(after and not before),loss=int(before and not after))
                c["both"]+=pair_wins==2
                local_counter[label+"/"+arm]=pair_wins
        physical+=sum(len(set_moves)//2 for i in range(2) for set_moves in
                      {v["actions"] for k,v in arms.items() if k.split("/")[1]==str(i)})
        rows.append(dict(name=name,both=local_counter,record=digest(file)))
        print(name,local_counter,flush=True)
    from pack_selection_runs import archive
    archive("paired-probe-returns",[folder/(r["name"]+".json") for r in rows])
    put(SURVEY/"paired-probe-returns-audit.json",encode(dict(totals=totals,rows=rows,
        unique_world_actions=physical,paired_search=digest(source),archive=digest(HERE/"paired-probe-returns.zip"))))


if __name__=="__main__":main()
