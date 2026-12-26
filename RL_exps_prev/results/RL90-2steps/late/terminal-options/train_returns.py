"""Select matched physical training cases and optimize an option policy on actual terminal rewards."""
import argparse,json
from collections import Counter
from hashlib import sha256
from banks import HERE,save
from trials import anchors,batch,summary,MENU
def augmented():
    pool=anchors("aug");failed=[a for a in pool if a["group"]=="augmented_loss"]
    matched={a["geometry"]:a for a in pool if a["group"]=="detour_control"}
    won=[a for a in pool if a["group"]=="augmented_win"]
    won.sort(key=lambda z:sha256(("late-options-fit"+z["geometry"]).encode()).hexdigest())
    return [a for triple in zip(failed,[matched[f["geometry"]] for f in failed],won) for a in triple]
def fit_stage():
    selected=augmented()
    save(HERE/"reward-fit-anchors.json",selected)
    batch("reward-fit",selected,["exit","exitwide","joint","slowplan","plan","planfirm","both"])
def evolve():
    import numpy as np
    rows=[json.loads(x) for f in ("reward-fit.jsonl","pilot.jsonl") for x in (HERE/f).read_bytes().splitlines()]
    names=["exit","exitwide","joint","slowplan","plan","planfirm","both"]
    stats={}
    for name in names:
        wins=losses=0
        gs={}
        for r in rows:
            a=r["runs"][name]["outcome"]=="SUCCESS";b=r["runs"]["parent"]["outcome"]=="SUCCESS"
            if a!=b:gs.setdefault(r["geometry"],[]).append(1 if a else -1)
        wins=sum(sum(s)>0 for s in gs.values());losses=sum(sum(s)<0 for s in gs.values())
        stats[name]=dict(wins=wins,losses=losses,objective=wins-1.7*losses)
    elite=sorted(names,key=lambda s:stats[s]["objective"],reverse=True)[:3]
    rng=np.random.default_rng(7911287);x=np.array([MENU[s] for s in elite],float)
    out={}
    for i in range(14):
        center=x[i%len(x)]
        p=np.clip(rng.normal(.75*center+.25*x.mean(0),np.maximum(x.std(0)*.65,[2,.13,.15,.15,.1,.21,.09])),
            [0,0,0,0,0,0,.08],[22,1.25,1.3,1.3,1,1,.95])
        p[0]=round(p[0]);p[5]=float(p[5]>.5)
        if i%4==0:p[1]=0
        if i%4==1:p[3]=0
        out["cem"+str(i)]=p.round(4).tolist()
    save(HERE/"learned-menu.json",out);save(HERE/"evolution.json",dict(training="observed terminal returns",scores=stats,elites=elite,seed=7911287))
    print("RL elites",elite,stats,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["fit","evolve"]);a=p.parse_args()
    if a.stage=="fit":fit_stage()
    else:evolve()
