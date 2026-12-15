"""Audit paired native learning from both frozen route checkpoints and registered T01 tapes."""
from collections import Counter
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
from check_geometry import HERE,BR,R,points
from check_worlds import forced_history
from reference86 import OFF
from roads89 import Actor,BlindView,Model,MOVES

RUN=BR/"runs"
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stateful(row,record):
    cmds=list(map(int,record["moves"]));grid=tuple(line.replace("A",".") for line in row["grid"])
    orig,=points(row["grid"],"A")
    views,status=forced_history(grid,orig,row["fuel"],row["health"],cmds)
    assert len(views)==len(cmds)+1 and status==record["status"]
    visits=Counter(grid[v["position"][1]][v["position"][0]] for v in views[1:] if v["moved"])
    assert visits["F"]==record["refuels"] and visits["R"]==record["repairs"]
    return cmds,views[:-1]
def check_final_only(row,record):
    board=row["grid"]; h=len(board);w=len(board[0]);(x,y),=points(board,"A")
    fuel=row["fuel"];health=row["health"];fcount=rcount=0
    status="RUNNING"
    for tick,letter in enumerate(record["moves"],1):
        assert status=="RUNNING"
        dx,dy=OFF[int(letter)];u=x+dx;v=y+dy
        valid=0<=u<w and 0<=v<h and "#" not in (board[v][u],board[v][x],board[y][u])
        fuel-=1;health-=tick%2==0
        if valid:
            x,y=u,v
            if board[y][x]=="F":fuel=100;fcount+=1
            if board[y][x]=="R":health=100;rcount+=1
        status=("SUCCESS" if board[y][x]=="B" else "EMPTY" if fuel==0 else "BROKEN" if health==0
                else "LIMIT" if tick>=8*w*h else "RUNNING")
    assert status==record["status"] and (fcount,rcount)==(record["refuels"],record["repairs"])
def audit(tag,arm):
    first=tag=="LR05p"
    folder=RUN/(tag+"-"+arm)
    train=R/"E-0020/train-t01/train.jsonl"
    data=rows(train)
    groups=read(RUN/"LR-LOCK/split.json")["rl"]
    order=np.random.default_rng(89006).permutation([i for a in groups.values() for i in a])[:512]
    updates=rows(folder/"updates.jsonl");records=rows(folder/"episodes.jsonl")
    captured=0 if first else len(rows(RUN/("LR05p-"+arm)/"episodes.jsonl"))
    assert [r["i"] for r in records]==list(order[captured:captured+len(records)]) and len(records)==16*len(updates)
    assert first or len(records)+captured==512
    net=Model()
    start=RUN/("LR04-"+arm)/"selected.pt"
    assert sha(start)==read(start.parent/"selection.json")["sha"]
    net.load_state_dict(torch.load(start,map_location="cpu",weights_only=True));net.eval()
    control=Model()
    control.load_state_dict(net.state_dict());control.eval()
    opt=torch.optim.Adam(net.physical.parameters(),lr=.001)
    gen=np.random.default_rng(89008)
    totals=Counter();drift=0.;graderr=0.;maxdp=0.
    for j,u in enumerate(updates):
        at=captured//16+j+1;assert u["update"]==at
        opt.zero_grad();examples=[]
        for r in records[j*16:j*16+16]:
            case=data[r["i"]]
            assert r["update"]==at
            for key in ("control","sampled"):
                e=r[key]
                assert e["name"]==case["name"] and e["family"]==case["family"] and len(e["moves"])==e["steps"]
                assert e["success"]==(e["status"]=="SUCCESS") and np.isclose(e["reward"],e["success"]-.0005*min(200,e["steps"]))
                check_final_only(case,e)
                totals[key+"_steps"]+=e["steps"];totals[key+"_wins"]+=e["success"]
            adv=r["sampled"]["reward"]-r["control"]["reward"]
            assert np.isclose(adv,r["advantage"]);totals["paired_nonzero_advantage"]+=adv!=0
            if first:
                cmd0,states0=stateful(case,r["control"])
                baseline_actor=Actor(control)
                for command,v0 in zip(cmd0,states0,strict=True):
                    v0=dict(v0)
                    v0["last_move"]=None if v0["last_move"] is None else MOVES[v0["last_move"]]
                    assert MOVES.index(baseline_actor(BlindView(**v0)))==command
                baseline_actor.inputs.cache_clear();baseline_actor.encoder.encode.cache_clear()
                baseline_actor.encoder.service.encode.cache_clear();baseline_actor.encoder.service.old.guard.inputs.cache_clear()
                cmds,views=stateful(case,r["sampled"])
                actor=Actor(net);inputs=[];prior=[];acts=[]
                for action,raw in zip(cmds,views,strict=True):
                    raw=dict(raw)
                    raw["last_move"]=None if raw["last_move"] is None else MOVES[raw["last_move"]]
                    x,p=actor.inputs(BlindView(**raw))
                    with torch.no_grad():s=net(torch.from_numpy(x),torch.from_numpy(p))
                    if np.count_nonzero(p)==1:
                        assert s.argmax().item()==action
                        continue
                    pp=s.softmax(-1).numpy().astype(float)
                    assert int(gen.choice(8,p=pp/pp.sum()))==action
                    inputs.append(x);prior.append(p);acts.append(action)
                if acts:
                    xx=torch.from_numpy(np.stack(inputs));pp=torch.from_numpy(np.stack(prior))
                    lp=net(xx,pp).log_softmax(-1)
                    (-(adv/128)*lp[torch.arange(len(acts)),acts].sum()).backward()
                    examples.append((xx[:16],pp[:16],lp[:16].detach().exp()))
                    totals["replayed_trainable_decisions"]+=len(acts)
                actor.inputs.cache_clear();actor.encoder.encode.cache_clear();actor.encoder.service.encode.cache_clear();actor.encoder.service.old.guard.inputs.cache_clear()
        if first:
            norm=float(torch.nn.utils.clip_grad_norm_(net.physical.parameters(),1));graderr=max(graderr,abs(norm-u["grad"]))
            opt.step()
            with torch.no_grad():dp=max((float((net(x,p).softmax(-1)-orig).abs().max()) for x,p,orig in examples),default=0.)
            drift=max(drift,abs(dp-u["physical"]))
        assert np.isfinite(u["grad"]+u["weights"]+u["physical"]) and u["peak"]<=.30*1024**3
        maxdp=max(maxdp,u["physical"])
    assert graderr<8e-5 and drift<2e-5
    totals.update(updates=len(updates),pairs=len(records))
    return dict(counts=dict(totals),max_physical_shift=maxdp,cpu_gradient_error=graderr if first else None,
                cpu_probability_shift_error=drift if first else None,episodes_sha256=sha(folder/"episodes.jsonl"))
if __name__=="__main__":
    torch.set_num_threads(1)
    tag,arm=sys.argv[1:3]
    payload=audit(tag,arm)
    with (HERE/(tag+"-"+arm+"-audit.json")).open("x",encoding="utf-8") as file:json.dump(payload,file,indent=2)
    print(json.dumps(payload))
