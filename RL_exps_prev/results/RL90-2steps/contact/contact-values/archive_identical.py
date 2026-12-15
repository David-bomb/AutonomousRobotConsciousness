"""Compare the actual public views in archived sibling trips that reach the very same service state."""
from collections import Counter
import json
from zipfile import ZipFile
import numpy as np
import torch
import contact_policy as pol
from contact_banks import HERE,OLD,put,rows
from contact_data import level
from maze.environment import Environment,Status

def run(lvl,prefix,trip,first_length):
    actions=prefix+bytes.fromhex(trip["actions"]);e=Environment(lvl,health_period=2)
    target=len(prefix)+first_length;pair=(None,None);seen={};view=None;following=None
    for i,a in enumerate(actions):
        assert e.status is Status.RUNNING
        v=e.view
        if i==target:
            view=v;previous=pair;q=pol.reference(v,pair)
            assert int(np.argmax(q))==a
        pair=v.fuel_distance,v.repair_distance;e.step(pol.MOVES[a]);x,y=e.position
        char=lvl.grid[y][x]
        if e.moved and char in "FR":
            seen.setdefault(char,dict(step=e.steps,position=[x,y],fuel=e.fuel,health=e.health))
            if e.steps>target and following is None:following=dict(type=char,step=e.steps,position=[x,y],fuel=e.fuel,health=e.health)
    assert view is not None and e.status.name==trip["outcome"]
    detail=dict(previous=previous,last_move=view.last_move.name,current=[view.fuel_distance,view.repair_distance],
        next_W9=int(q.argmax()),next_scores=list(map(float,q)),following_service=following,first_of_each_type=seen,
        terminal=e.status.name,terminal_step=e.steps,terminal_position=e.position)
    return view,actions[target:],detail

def main():
    torch.set_num_threads(1)
    bank=rows("archived");lookup={r["geometry"]:(i,r) for i,r in enumerate(bank)}
    previous=json.loads((HERE/"archived-contact-mechanisms.json").read_bytes())["opposite_cases"]
    details=[];counts=Counter()
    with ZipFile(OLD/"initial-branch-trips.zip") as iz, ZipFile(OLD/"early-physical-trips.zip") as ez:
        for pair in previous:
            i,row=lookup[pair["geometry"]];key=f"{i:05}.json";ini=json.loads(iz.read(key))
            t=pair["step"];full=ini["runs"] if t==0 else next(x["runs"] for x in json.loads(ez.read(key))["forks"] if x["t"]==t)
            prefix=bytes.fromhex(ini["runs"][str(ini["original"])]["actions"])[:t]
            inputs=[run(level(row),prefix,full[str(pair[s]["action"])],pair[s]["length"]) for s in ("first","second")]
            (va,sa,a),(vb,sb,b)=inputs
            assert (va.position,va.fuel,va.health)==(vb.position,vb.fuel,vb.health) and a["terminal"]!=b["terminal"]
            delta=[[x,y,ca,cb] for y,(ra,rb) in enumerate(zip(va.memory,vb.memory,strict=True))
                   for x,(ca,cb) in enumerate(zip(ra,rb,strict=True)) if ca!=cb]
            divergence=next(i for i,(u,v) in enumerate(zip(sa,sb)) if u!=v)
            counts["different_memory"]+=bool(delta);counts["different_previous_readings"]+=a["previous"]!=b["previous"]
            counts["different_last_move"]+=a["last_move"]!=b["last_move"];counts["different_next_action"]+=divergence==0
            details.append(dict(geometry=pair["geometry"],name=row["name"],fork=t,sibling_actions=[pair["first"]["action"],pair["second"]["action"]],
                contact_position=va.position,contact_step=t+pair["first"]["length"],memory_cell_differences=delta,
                common_following_actions=divergence,first=a,second=b))
    put(HERE/"identical-contact-followups.json",dict(n=len(details),counts=counts,cases=details))
    print(len(details),counts,flush=True)
if __name__=="__main__":main()
