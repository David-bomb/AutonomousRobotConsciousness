"""Verify E86 physical action sampling and the registered native gradient from recorded T01 prefixes."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import torch
from audit_panel import HERE,BR,load_names,read,sha
from check_worlds import forced_history
from reference86 import points
sys.path.insert(0,str(BR))
from actor86 import Actor,Head,BlindView,MOVES

def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
def main(tag):
    root=BR/"runs"/tag
    idx,bank=load_names("fit",100)
    path=BR/"runs/CW03p"
    pilot=read(path/"result.json")
    limit=pilot["selected_updates"]
    files={}; totals={}
    budget=read(BR/"runs/CW01/result.json")["budget"]
    torch.set_num_threads(1)
    for mode in ("both","none"):
        entries=rows(root/f"episodes-{mode}.jsonl"); updates=rows(root/f"updates-{mode}.jsonl")
        before=rows(path/f"episodes-{mode}.jsonl") if tag=="CW03" else []
        start=len(before)//4
        assert len(entries)==4*len(updates)==4*((limit-2) if start else 2)
        assert [e["episode"]["name"] for e in entries]==list(idx)[len(before):len(before)+len(entries)]
        torch.manual_seed(86003);net=Head().eval()
        optimizer=torch.optim.Adam(net.parameters(),lr=.015)
        rng=np.random.default_rng(86004)
        steps=trainable=0;worst=0.;best_shift=0.; max_norm_error=0.;delta=0.
        successes=sum(e["episode"]["success"] for e in before)
        for j,u in enumerate(updates):
            group=entries[4*j:4*j+4]
            n=4*(start+j);avg=successes/n if n else .5
            assert u["update"]==start+j+1 and u["baseline"]==avg
            rewards=[r["episode"]["success"] for r in group]
            assert u["rewards"]==rewards
            successes+=sum(rewards)
            blocks=[]
            optimizer.zero_grad(set_to_none=True)
            for record in group:
                e=record["episode"]; name=e["name"];case=bank[name]
                seq=list(map(int,e["moves"]))
                grid=tuple(r.replace("A",".") for r in case["grid"]); origin,=points(case["grid"],"A")
                v,status=forced_history(grid,origin,case["fuel"],case["health"],seq)
                assert status==e["status"] and len(seq)==e["steps"] and len(v)==len(seq)+1
                assert len(record["sampled"])==record["decision_count"]
                visits=Counter(grid[b["position"][1]][b["position"][0]] for b in v[1:] if b["moved"])
                assert (visits["F"],visits["R"])==(e["refuels"],e["repairs"])
                trainable+=record["decision_count"];steps+=len(seq)
                if tag!="CW03p":
                    continue
                actor=Actor(mode,budget);saved=iter(record["sampled"]);features=[];priors=[];acts=[]
                for action,raw in zip(seq,v[:-1],strict=True):
                    raw=dict(raw)
                    raw["last_move"]=None if raw["last_move"] is None else MOVES[raw["last_move"]]
                    x,p=actor.inputs(BlindView(**raw))
                    with torch.no_grad():s=net(torch.from_numpy(x),torch.from_numpy(p))
                    if np.count_nonzero(p>-9999)<=1:
                        assert s.argmax().item()==action
                        continue
                    d=next(saved)
                    prob=s.softmax(0).numpy().astype(np.float64);prob/=prob.sum()
                    assert int(rng.choice(8,p=prob))==action==d["command"]
                    worst=max(worst,abs(float(s.log_softmax(0)[action])-d["log_p"]))
                    features.append(x);priors.append(p);acts.append(action)
                assert next(saved,None) is None
                if acts:
                    xx=torch.from_numpy(np.stack(features));pp=torch.from_numpy(np.stack(priors))
                    logits=net(xx,pp)
                    lp=logits.log_softmax(1)[torch.arange(len(acts)),acts]
                    (-(e["success"]-avg)*lp.sum()/4).backward()
                    blocks.append((xx,pp,logits.detach()))
                actor.clear()
            assert u["n_shared"]==sum(r["decision_count"] for r in group)
            assert np.isfinite(u["gradient_norm"]) and np.isfinite(u["max_probability_change"])
            best_shift=max(best_shift,u["max_probability_change"])
            if tag=="CW03p":
                norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1))
                max_norm_error=max(max_norm_error,abs(norm-u["gradient_norm"]))
                optimizer.step()
                max_shift=0.;flips=0
                with torch.no_grad():
                    for xx,pp,old in blocks:
                        now=net(xx,pp)
                        max_shift=max(max_shift,float((now.softmax(1)-old.softmax(1)).abs().max()))
                        flips+=int((old.argmax(1)!=now.argmax(1)).sum())
                assert abs(max_shift-u["max_probability_change"])<3e-5 and flips==u["changed_argmax_this_step"]
        if tag=="CW03p":
            assert worst<3e-5 and max_norm_error<2e-4
            frozen=torch.load(root/f"{mode}.pt",map_location="cpu",weights_only=True)["head"]
            per_parameter={k:float((t-frozen[k]).abs().max()) for k,t in net.state_dict().items()}
            delta=max(per_parameter.values())
        totals[mode]=dict(episodes=len(entries),steps=steps,trainable=trainable,finishes=sum(r["episode"]["success"] for r in entries),
                          probability_shift=best_shift,sha256=sha(root/f"{mode}.pt"))
        if tag=="CW03p":totals[mode].update(cpu_logprob_error=worst,cpu_gradient_norm_error=max_norm_error,parameter_difference=delta,by_parameter=per_parameter)
    name=tag+("-parameter-audit.json" if "--parameters" in sys.argv else "-audit.json")
    with (HERE/name).open("x",encoding="utf-8") as file:json.dump(totals,file,indent=2)
    print(json.dumps(totals))
if __name__=="__main__":
    main(sys.argv[1])
