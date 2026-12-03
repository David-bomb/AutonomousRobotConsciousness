"""Verify E89 paired T01 logs, physical states, sampling, target costs and held-out information."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from check_geometry import HERE,BR,R,points,distances,neighbors
from check_worlds import forced_history
from roads89 import BlindView,Model,RoadEncoder,MOVES

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
def to_view(row):
    d=dict(row)
    if d["last_move"] is not None:d["last_move"]=MOVES[d["last_move"]]
    return BlindView(**d)
def json_view(view):
    return dict(memory=list(view.memory),window=list(view.window),position=list(view.position),
                dx=view.dx,dy=view.dy,fuel_distance=view.fuel_distance,repair_distance=view.repair_distance,
                last_move=view.last_move.name if view.last_move is not None else None,moved=view.moved)
def lmask(v):
    mask=np.array(["#" not in (v.window[1+dy][1+dx],v.window[1+dy][1],v.window[1][1+dx]) for dx,dy in (m.value for m in MOVES)])
    if not mask.any():mask[0]=True
    return mask
def collect(tag):
    out=BR/"runs"/tag
    ix=rows(out/"index.jsonl")
    assert len(ix)==read(out/"result.json")["maps"] and sha(out/"index.jsonl")==read(out/"result.json")["index"]
    split=read(BR/"runs/LR-LOCK/split.json")
    pilot=tag=="LR01p"
    expected={(i,role):(fam,k) for role in ("fit","tune","held") for fam,group in split[role].items()
              for k,i in enumerate(group) if ((role=="fit" and k<2)==pilot and (pilot or tag=="LR01t-"+fam))}
    assert set(expected)=={(r["i"],r["role"]) for r in ix} and len(expected)==len(ix)
    bank=rows(R/"E-0020/train-t01/train.jsonl")
    allowed={r["name"] for r in ix}
    labels={}
    with (R/"E-0041/runs/Y01L/labels.jsonl").open("rb") as f:
        for line in f:
            rec=json.loads(line)
            if rec["name"] in allowed:labels[rec["name"]]=rec["path"]
    model=Model()
    model.service.load_state_dict(torch.load(R/"E-0041/runs/Y05/frozen.pt",weights_only=True,map_location="cpu"))
    torch.set_num_threads(1)
    totals=Counter();classes=Counter();terminals=Counter()
    for r in ix:
        i,role=r["i"],r["role"]
        fam,k=expected[i,role]
        assert sha(out/r["trace"])==r["trace_sha"] and sha(out/r["data"])==r["sha"]
        log=read(out/r["trace"]);case=bank[i]; name=case["name"]
        assert name==r["name"]==log["name"] and fam==case["family"] and log["role"]==role
        board=tuple(row.replace("A",".") for row in case["grid"])
        origin,=points(case["grid"],"A");goal,=points(board,"B");width=len(board[0])
        fields={y*width+x:distances(board,[(x,y)],goal if (x,y)!=goal else None) for x,y in points(board,"BFR")}
        num=lambda p:p[1]*width+p[0]
        def costs(p,sites):
            result=np.full((len(sites),8),-1,np.int8);reasons=[]
            legal=list(neighbors(board,p))
            for j,site in enumerate(sites):
                field=fields[int(site)]
                if num(p)==site:
                    reasons.append("at-address");continue
                if p not in field:
                    reasons.append("unreachable-before-goal");continue
                reasons.append("reachable")
                for a,q in legal:
                    if q in field:result[j,a]=1+field[q]-field[p]
            return result,reasons
        enc=RoadEncoder(model.service)
        with np.load(out/r["data"],allow_pickle=False) as data:
            for arm in ("W","L"):
                eo=log[arm]["episode"]; seq=list(map(int,eo["moves"]))
                views,status=forced_history(board,origin,case["fuel"],case["health"],seq)
                assert len(views)==1+len(seq) and status==eo["status"] and len(seq)==eo["steps"]
                history=[to_view(v) for v in views[:-1]]
                assert len(set(history))==eo["unique"]
                assert all(n["moved"] for n in views[1:])
                visits=Counter(board[v["position"][1]][v["position"][0]] for v in views[1:] if v["moved"])
                assert visits["F"]==eo["refuels"] and visits["R"]==eo["repairs"]
                if arm=="W":
                    assert [list(v["position"]) for v in views]==labels[name] and status=="SUCCESS"
                quarter=k%4 if role=="fit" and arm=="L" else 0
                assert eo["quarter"]==quarter
                for t,(a,got) in enumerate(zip(seq,eo["origins"],strict=True)):
                    coin=int.from_bytes(hashlib.sha256(f"89002/{name}/{t}".encode()).digest()[:8],"big")
                    source="W" if arm=="W" else ("O" if coin<quarter*2**62 else "P")
                    assert got==source
                    classes[source]+=1
                    if arm=="L" and pilot:
                        v=history[t]; _,rank,pub,base,sites=enc.service.encode(v)
                        legal=lmask(v);pub=np.where(legal[pub],pub,np.flatnonzero(legal)[0])
                        pred=pub
                        if source=="O":
                            cc,_=costs(v.position,sites)
                            pred=np.where((cc==0).any(1),(cc==0).argmax(1),pub)
                        wt=torch.from_numpy(rank).softmax(-1).numpy()
                        score=.6*np.bincount(pred,weights=wt,minlength=8)+.4*np.eye(8)[base]+.02*legal/legal.sum()
                        arg=int(np.where(legal,score,-1).argmax())
                        for j,q in neighbors(board,v.position):
                            if q==goal:arg=j
                        assert arg==a,(name,t,source,arg,a)
                times=np.rint(np.linspace(0,len(seq)-1,4)).astype(int)
                assert [z["step"] for z in log[arm]["frames"]]==list(times)
                distinct=len({history[t] for t in times})
                assert log[arm]["distinct_frames"]==distinct
                totals["frames"]+=4;totals["unique_selected_within_episode"]+=distinct
                for slot,(t,z) in enumerate(zip(times,log[arm]["frames"])):
                    v=history[t]
                    assert json_view(v)==z["view"]
                    sites=z["sites"];legal=lmask(v)
                    assert list(legal)==z["legal"]
                    cc,reasons=costs(v.position,sites)
                    sel=data[arm+"_slot"]==slot
                    assert reasons==z["reasons"] and np.array_equal(data[arm+"_price"][sel],cc)
                    skipped=[]
                    for x,y in points(v.memory,"FR"):
                        s=y*width+x
                        if s not in sites:
                            skipped.append(dict(site=s,kind=v.memory[y][x],reason="at-address" if (x,y)==v.position else "unavailable-type"))
                    assert skipped==z["excluded"]
                    if pilot:
                        x,pub,base,re_sites,weights,_,finish=enc.encode(v)
                        assert np.array_equal(x,data[arm+"_x"][sel]) and list(re_sites)==sites
                        assert list(pub)==z["public"] and int(base)==z["base"] and finish==z["finish"]
                        assert np.allclose(weights,z["weights"],rtol=0,atol=1e-7)
                    totals["address_rows"]+=len(sites);totals["priced_actions"]+=int((cc>=0).sum());totals["excluded_sites"]+=len(skipped)
                terminals[arm+"."+status]+=1
                totals[arm+"_ticks"]+=len(seq)
        enc.encode.cache_clear();enc.service.encode.cache_clear();enc.service.old.guard.inputs.cache_clear()
    payload=dict(tag=tag,maps=len(ix),counts=dict(totals),sources=dict(classes),terminals=dict(terminals),
                 all_L_commands_rederived=pilot,all_four_views_labels_verified=True,all_raw_feature_bytes_rebuilt=pilot,
                 index_sha256=sha(out/"index.jsonl"))
    with (HERE/(tag+"-audit.json")).open("x",encoding="utf-8") as file:json.dump(payload,file,indent=2)
    print(json.dumps(payload))
if __name__=="__main__":
    collect(sys.argv[1])
