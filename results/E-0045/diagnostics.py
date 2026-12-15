"""After-freeze reviewer controls on saved held probabilities and ten T01 witness tapes."""
from collections import Counter,defaultdict
import json
from time import perf_counter_ns

from common import TRAIN,TRACES,RUNS,bank,start,write,append,sha,environment,MOVES,BlindView,Status
from policy_impl import load_policy
from segments import graph
import numpy as np
import torch


def held_report():
    with np.load(RUNS/"Z01PT/held.npz") as f:
        p={k:f[k] for k in f.files}
    with np.load(RUNS/"Z01D2/held.npz") as f:
        action=f["a"]; support=f["ctx"][:,8:10].sum(1).astype(int)
    logs=np.column_stack((p["log_i"],p["log_j"]))
    loss=np.where(p["y"][:,None],-logs,-np.log(-np.expm1(logs)))
    delta=loss[:,1]-loss[:,0]
    cond=np.digitize(np.exp(logs[:,0]),[.01,.1,.5])
    s=defaultdict(lambda:[[],[],[]])
    for i in np.flatnonzero(p["length"]>1):
        key=tuple(map(int,(p["map"][i],p["length"][i],action[i],p["k"][i],cond[i])))
        s[key][support[i]].append(i)
    marginal={}
    for n in range(3):
        mask=(p["length"]>1)&(support==n)
        maps=np.unique(p["map"][mask])
        marginal[n]=dict(n=int(mask.sum()),maps=len(maps),strata=sum(bool(r[n]) for r in s.values()),
                         mean_loss_change=float(np.mean([delta[mask&(p["map"]==m)].mean() for m in maps])) if len(maps) else None)
    matched={}
    for a,b in ((0,1),(0,2),(1,2)):
        bymap=defaultdict(list)
        count=0
        for key,row in s.items():
            left,right=row[a],row[b]
            if left and right:
                bymap[key[0]].append([delta[left].mean(),delta[right].mean()])
                count+=1
        mean=np.mean([np.mean(v,axis=0) for v in bymap.values()],axis=0).tolist() if bymap else None
        matched[f"{a}-{b}"]=dict(maps=len(bymap),strata=count,mean_loss_changes=mean)
    return dict(by_support=marginal,matched=matched,all_three=sum(all(r) for r in s.values()),
                bins=[.01,.1,.5],strata=len(s))


def main():
    out=start("Z-DIAG",dict(panel="first fit witness per family",cpu_threads=1,
                           product_sha=sha(RUNS/"Z01PT/independent.pt"),joint_sha=sha(RUNS/"Z01PT/joint.pt")))
    write(out/"support.json",held_report())
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    fit=json.loads((RUNS/"Z01D2/split.json").read_bytes())["fit"]
    selected={}
    for name in fit:
        selected.setdefault(name.split("-")[-2],name)
    assert len(selected)==10
    cases={r["name"]:r for r in bank(TRAIN) if r["name"] in selected.values()}
    moves={r["name"]:r["moves"] for r in bank(TRACES) if r["name"] in selected.values() and r["mode"]=="witness"}
    write(out/"panel.json",selected)
    counts=Counter();times=defaultdict(list);episodes=[]
    with torch.inference_mode():
        for mi,name in enumerate(selected.values()):
            env=environment(cases[name])
            tape=moves[name]
            actors={arm:load_policy(RUNS/"Z01PT"/(arm+".pt")) for arm in ("independent","joint")}
            prev={arm:0 for arm in actors}
            env_ns=0
            for t,command in enumerate(tape):
                assert env.status is Status.RUNNING
                v=BlindView.observe(env.view); actions={};proposals={};base={}
                order=("independent","joint") if (mi+t)%2==0 else ("joint","independent")
                for arm in order:
                    t0=perf_counter_ns()
                    actions[arm]=MOVES.index(actors[arm](v))
                    ns=perf_counter_ns()-t0
                    times[arm].append(ns);prev[arm]+=ns
                    base[arm],proposals[arm],_=actors[arm].inputs(v)
                assert base["independent"]==base["joint"]
                g=graph(v)
                edges=len(g[1]);uncertain=int(((g[4]>1)&g[7].any(1)).sum())
                pi,pj=proposals["independent"],proposals["joint"]
                ai,aj=actions["independent"],actions["joint"]
                counts.update(views=1,edges=edges,long_uncertain=uncertain,proposal_diff=int(pi!=pj),
                              action_diff=int(ai!=aj),joint_accept_on_proposal_diff=int(pi!=pj and pj!=base["joint"] and aj==pj),
                              product_accept_on_proposal_diff=int(pi!=pj and pi!=base["independent"] and ai==pi))
                append(out/"decisions.jsonl",dict(name=name,step=t,edges=edges,long_uncertain=uncertain,base=base["joint"],
                    pi=pi,pj=pj,ai=ai,aj=aj,ns_i=times["independent"][-1],ns_j=times["joint"][-1]))
                t0=perf_counter_ns();env.step(MOVES[int(command)]);env_ns+=perf_counter_ns()-t0
            assert env.status is Status.SUCCESS
            episodes.append(dict(name=name,commands=len(tape),actor_ms={k:v/1e6 for k,v in prev.items()},env_ms=env_ns/1e6))
    result=dict(counts=counts,mean_edges=counts["edges"]/counts["views"],mean_uncertain_long=counts["long_uncertain"]/counts["views"],
                timing_ms={k:dict(mean=np.mean(v)/1e6,median=np.median(v)/1e6,p95=np.percentile(v,95)/1e6) for k,v in times.items()},
                episodes=episodes)
    write(out/"result.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="episodes"}),flush=True)


if __name__=="__main__":
    main()
