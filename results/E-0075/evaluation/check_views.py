"""Audit shared witness observations, complete-path failures, effective sizes and matching of time budgets."""
import json
import math
from pathlib import Path
from statistics import mean
import sys
HERE=Path(__file__).resolve().parent
BR=HERE.parent
RUN=BR/"runs"
R=BR.parent
sys.path.insert(0,str(R/"E-0073/evaluation"))
from check_panel import MOVES,distances,fit_by_family,geometry,order,read,sha,subset

def expected_names():
    groups=fit_by_family()
    arms=[order(7501,groups[f]) for f in ("trees","mazes")]
    pilot=arms[0][:6]+arms[1][:6]
    held=arms[0][6:38]+arms[1][6:38]
    reserve=set(pilot+held)
    other=set(n for f,group in groups.items() if f not in ("trees","mazes") for n in group)
    baskets=[order(7502,set(g)-reserve) for g in (groups["trees"],groups["mazes"],other)]
    training=[n for u in range(66) for basket,count in zip(baskets,(3,3,2)) for n in basket[count*u:count*(u+1)]]
    return pilot,held,training

def main(phase):
    assert phase in ("DP01p","DP01t")
    p,t,_=expected_names()
    names=p if phase=="DP01p" else t
    wit=R/"E-0020/train-t01/custodian/routes.jsonl"
    assert sha(wit)=="c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"
    bank={r["name"]:r for r in subset(R/"E-0020/train-t01/train.jsonl",set(names))}
    paths={r["name"]:r["path"] for r in subset(wit,set(names))}
    folder=RUN/phase
    reports=[json.loads(line) for line in (folder/"maps.jsonl").read_bytes().splitlines()]
    result=read(folder/"result.json")
    assert [r["name"] for r in reports]==names
    labels=sorted({k for k in result["all"] if k.startswith(("P","R"))})
    all_views=[]
    structural=[]
    for case in reports:
        grid=bank[case["name"]]["grid"]
        adj=geometry(grid)
        sensors=[distances(adj,[(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c==kind]) for kind in "FR"]
        path=paths[case["name"]]
        depths=[min(len(path)-2,int(f*(len(path)-1))) for f in (.15,.40,.65)]
        assert [v["step"] for v in case["views"]]==depths
        commands=[str(MOVES.index((b[0]-a[0],b[1]-a[1]))) for a,b in zip(path,path[1:depths[-1]+1])]
        assert "".join(commands)==case["witness_commands"]
        for v in case["views"]:
            pos=tuple(v["pos"])
            assert pos==tuple(path[v["step"]]) and [s.get(pos) for s in sensors]==v["readings"]
            w=len(grid[0])
            d=distances(adj,[(v["target"]%w,v["target"]//w)])
            correct={i for i,next_pos in adj[pos] if d[next_pos]+1==d[pos]}
            assert set(v["correct"])==correct
            assert len({v[k]["eligible"] for k in labels})==1
            for k in labels:
                row=v[k]
                assert row["eligible"]==(row["reason"] in ("sample","zero_weight","empty_path_set") and any(x is not None and x>0 for x in v["readings"]))
                prop=row["proposal"]
                assert all(0<=q<=1+1e-6 for q in prop) and abs(1-sum(prop))<1e-6
                assert abs(sum(prop[i] for i in correct)-row["mass"])<2e-6
                if row.get("draws",0):
                    weights=[math.exp(float(t)) for t in row["log_weights"] if t is not None]
                    assert row["draws"]==row["K"]==len(row["log_weights"]) and len(weights)==row["positive"]
                    ess=sum(weights)**2/sum(x*x for x in weights) if weights else 0
                    assert abs(row["ess"]-ess)<1e-7 and abs(row["evidence"]-sum(weights)/row["K"])<1e-7
            all_views.append(v)
            if v["P8"]["eligible"]:
                structural.append(v)
    for group,views in (("all",all_views),("eligible",structural)):
        assert result[group]["n"]==len(views)
        if views:
            for k in labels:
                for f in ("positive","ess","mass","accuracy","seconds","full_seconds"):
                    assert abs(mean(v[k].get(f,0) for v in views)-result[group][k][f])<1e-7
    if phase=="DP01p":
        def time_for(arm):
            return sum(v[arm]["seconds"] for v in structural)
        chosen=min((8,16,32),key=lambda n:(abs(time_for("R"+str(n))-time_for("P8")),n))
        assert result["time_K"]==chosen
    else:
        assert result["time_K"]==read(RUN/"DP01p/result.json")["time_K"]
    audit=dict(phase=phase,maps=len(names),views=len(all_views),eligible=len(structural),
               time_K=result["time_K"],per_arm=result["eligible"],maps_sha256=sha(folder/"maps.jsonl"))
    with (HERE/(phase+"-audit.json")).open("x",encoding="utf-8") as file:
        json.dump(audit,file,indent=2)
    print(phase,"eligible",len(structural),"time K",result["time_K"],result["eligible"].get("delta_P_R8"))
if __name__=="__main__":
    main(sys.argv[1])
