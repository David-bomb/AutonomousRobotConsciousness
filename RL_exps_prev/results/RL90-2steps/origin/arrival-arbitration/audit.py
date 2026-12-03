"""Independent integer ledger and exact paired terminal comparisons."""
from collections import Counter,defaultdict
from math import comb
import json
import hashlib
from banks import HERE,RUN,rows,write,sha
import origin
import numpy as np

DELTAS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

def geometry(grid):
    lines=tuple("".join("#" if c=="#" else "." for c in line) for line in grid)
    candidates=[]
    for _ in range(4):
        candidates+=["\n".join(lines),"\n".join(lines[::-1])]
        lines=tuple(map("".join,zip(*lines[::-1])))
    return hashlib.sha256(min(candidates).encode()).hexdigest()

def replay(r,t,actions):
    g=r["grid"];w=len(g[0]);h=len(g)
    x,y=next((x,y) for y,line in enumerate(g) for x,c in enumerate(line) if c=="A")
    fuel,health=r["fuel"],r["health"];seen=set();first=None;outcome="RUNNING"
    for step,d in enumerate(actions,1):
        assert outcome=="RUNNING"
        dx,dy=DELTAS[int(d)];xx,yy=x+dx,y+dy
        assert 0<=xx<w and 0<=yy<h and g[yy][xx]!="#"
        assert not (dx and dy) or (g[y][xx]!="#" and g[yy][x]!="#")
        x,y=xx,yy;c=g[y][x];fuel=100 if c=="F" else fuel-1;health=100 if c=="R" else health-(step%2==0)
        if c in "FR":
            seen.add(c);first=first or [step,c]
        if c=="B":outcome="SUCCESS"
        elif fuel==0:outcome="EMPTY"
        elif health==0:outcome="BROKEN"
        elif step>=8*w*h:outcome="LIMIT"
    assert [list((x,y)),fuel,health]==t["end"] and outcome==t["outcome"] and first==t["first"]
    assert (len(seen)==2)==t["both"] and t["steps"]==len(actions)
    return len(actions)

def mc(win,loss):
    n=win+loss
    return min(1.,2*sum(comb(n,i) for i in range(min(win,loss)+1))/2**n) if n else 1.

def main():
    meta=json.loads((HERE/"model.json.training.json").read_bytes())
    frozen=json.loads((HERE/"weights.json").read_bytes())
    stats=Counter();by_source=defaultdict(Counter);by_map=Counter();map_effects=defaultdict(set)
    fit={r["name"]:r for r in rows("fit")}
    for filename in meta["files"]:
        item=json.loads((HERE/"fit"/filename).read_bytes());r=fit[item["name"]];t=item["natural"]
        assert geometry(r["grid"])==item["geometry"]==r["geometry"]
        stats["geometries_rehashed"]+=1
        stats["fit_driving_steps"]+=replay(r,t,t["actions"])
        stats["full_natural_fit"]+=t["outcome"]!="RUNNING"
        stats["fit_maps"]+=1
        for event in item["examples"]:
            true=event["branches"];votes=event["votes"];base=int(true[str(votes[0])]["outcome"]=="SUCCESS")
            vals=[int(true[str(a)]["outcome"]=="SUCCESS") for a in votes]
            for k,ok in zip(("nine","six","safe"),vals):by_map[k]+=ok
            by_map["oracle"]+=max(vals);by_map["examples"]+=1
            for a,t in true.items():
                suffix=t["actions"]
                assert suffix[0]==a
                count=replay(r,t,item["natural"]["actions"][:event["step"]]+suffix)
                stats["fit_completed_branches"]+=1
                stats["fit_replayed_branch_actions_including_prefix"]+=count
                stats["fit_recorded_suffix_actions"]+=len(suffix)
                if int(a)==votes[0]:continue
                source="+".join(n for n,v in zip(("opening","safe"),votes[1:]) if int(a)==v)
                sign=int(t["outcome"]=="SUCCESS")-base;label=("win" if sign>0 else "lose" if sign<0 else "same")
                by_source[source][label]+=1
                if sign:map_effects[label].add(r["name"])
    validation={};posterior={};service_types={}
    cut=meta["initial_kind_validation"]["trained_stock_cut"]
    initial_cut={}
    for initial_kind in ("F","R"):
        population=[r for r in fit.values() if ("F" if r["health"]>r["fuel"] else "R")==initial_kind]
        vals=[2*r["health"]-r["fuel"] for r in population]
        initial_cut[initial_kind]=dict(count=len(population),low=min(vals),high=max(vals),
            errors=[dict(name=r["name"],geometry=r["geometry"],fuel=r["fuel"],health=r["health"],statistic=v)
                    for r,v in zip(population,vals) if (v>=cut)!=(initial_kind=="F")])
    for stage in ("pick","hold-1","hold-2"):
        folder=HERE/stage;data=rows(stage)
        logs=[];paired={};orders=defaultdict(Counter)
        for r in data:
            item=json.loads((folder/(r["name"]+".json")).read_bytes())
            assert item["geometry"]==r["geometry"]
            assert geometry(r["grid"])==r["geometry"]
            stats["geometries_rehashed"]+=1
            target="F" if r["health"]>r["fuel"] else "R"
            for mode,t in item["out"].items():
                assert t["outcome"]!="RUNNING"
                stats[stage+"_full_actions"]+=replay(r,t,t["actions"])
                stats[stage+"_full_routes"]+=1
                k="none" if not t["first"] else "same" if t["first"][1]==target else "other"
                orders[mode][k]+=1;orders[mode][k+"_success"]+=t["outcome"]=="SUCCESS"
            logs.append(dict(name=item["name"],geometry=item["geometry"],natural=item["out"]["nine"]))
        summary=json.loads((folder/"summary.json").read_bytes())
        for k,z in summary["results"].items():paired[k]=mc(len(z["wins"]),len(z["losses"]))
        validation[stage]={**summary,"mcnemar_exact":paired}
        service_types[stage]=orders
        x,y,geos=origin.training_data(logs,{r["name"]:r for r in data})
        pp=origin.probabilities(x,frozen["model"]["origin"]);correct=(pp>=.5)==y
        borderline=(x[:,2]>=21)&(x[:,2]<=29)
        posterior[stage]=dict(observations=len(x),geometries=len(set(geos)),correct=int(correct.sum()),
            brier=float(np.mean((pp-y)**2)),errors_on_geometries=len(set(geos[~correct])),
            stock_sign=int(((x[:,2]>0)==y).sum()),stock_threshold=int(((x[:,2]>=cut)==y).sum()),
            shorter_current=int(((x[:,3]>0)==y).sum()),borderline_21_29=dict(states=int(borderline.sum()),
            maps=len(set(geos[borderline])),correct=int(correct[borderline].sum()),
            threshold_correct=int(((x[borderline,2]>=cut)==y[borderline]).sum())))
    parents=("wave9/first_combined.py","wave9/selection.json","wave9/seal.json","wave6/final_entry.py",
             "wave6/selection.json","wave6/seal.json","survey/opening_model.py","survey/opening.pt",
             "transfer/first-choice/first_policy.py","transfer/first-choice/frozen.pt","fuelreturn/fuel_policy.py",
             "fuelreturn/weights.json","fuelreturn/runtime.py","margins/arrival-margin/arrival_policy.py",
             "margins/arrival-margin/frozen.pt","margins/arrival-margin/margin_view.dll","margins/arrival-margin/seal.json")
    write(HERE/"audit.json",dict(ledger=stats,training_conditional=by_map,training_source=by_source,
          training_map_effects={k:sorted(v) for k,v in map_effects.items()},terminal=validation,origin_validation=posterior,
          initial_training_threshold=dict(cut=cut,types=initial_cut),physical_first_service=service_types,
          source_files={p:sha(RUN/p) for p in parents}))
    print(stats,by_map,by_source,posterior,flush=True)

if __name__=="__main__":
    main()
