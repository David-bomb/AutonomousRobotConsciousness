"""Isolate physical feasibility from decisions for every adjacent higher-stock training loss."""
from collections import Counter
import json
from banks import HERE,rows,write
from core import advance,env_for,q9
from quantify import first_difference


def check(row,low,high,action):
    good=low["trips"][action]["actions"];bad=high["trips"][action]["actions"]
    ix=first_difference(good,bad)
    assert 0<ix<min(len(good),len(bad))
    poorer=env_for(row,low["delta"]);richer=env_for(row,high["delta"])
    visits=[];pair=(None,None)
    for step,digit in enumerate(good[:ix],1):
        old=advance(poorer,int(digit));pair=advance(richer,int(digit));assert old==pair
        symbol=richer.level.grid[richer.position[1]][richer.position[0]]
        if symbol in "FR":visits.append([step,symbol])
    assert poorer.position==richer.position
    assert (poorer.fuel,poorer.health)!=(richer.fuel,richer.health)
    assert int(q9(poorer.view,pair).argmax())==int(good[ix])
    assert int(q9(richer.view,pair).argmax())==int(bad[ix])
    switch=dict(step=ix+1,position=richer.position,previous=pair,
        distances=[richer.view.fuel_distance,richer.view.repair_distance],visits_before=visits,
        low_stock=[poorer.fuel,poorer.health],high_stock=[richer.fuel,richer.health],
        low_action=int(good[ix]),high_action=int(bad[ix]))
    for digit in good[ix:]:advance(richer,int(digit))
    assert richer.status.name=="SUCCESS" and richer.steps==len(good)
    return dict(name=row["name"],geometry=row["geometry"],first_action=int(action),
        low=low["stock"],high=high["stock"],low_policy_steps=len(good),high_policy_outcome=high["trips"][action]["outcome"],
        high_policy_steps=len(bad),changed_decision=switch,fixed_path_high=dict(actions=good,steps=richer.steps,
        outcome=richer.status.name,position=richer.position,stock=[richer.fuel,richer.health]))


def main():
    pool={r["name"]:r for r in rows("fit")};counts=Counter();cases=[]
    for path in sorted((HERE/"fit").glob("*.json")):
        record=json.loads(path.read_bytes());row=pool[record["name"]]
        for axis,j in (("fuel",0),("health",1)):
            banks=sorted((b for b in record["budgets"] if b["delta"][1-j]==0),key=lambda b:b["stock"][j])
            for low,high in zip(banks,banks[1:]):
                for a,t in low["trips"].items():
                    if t["outcome"]!="SUCCESS" or high["trips"][a]["outcome"]=="SUCCESS":continue
                    result=check(row,low,high,a);result["axis"]=axis;cases.append(result)
                    counts[axis+"_positive_replays"]+=1
                    counts[axis+"_pre_service_divergence"]+=not result["changed_decision"]["visits_before"]
    write(HERE/"fixed-path.json",dict(counts=counts,cases=cases))
    print("Fixed-route high-stock controls",counts,flush=True)


if __name__=="__main__":main()
