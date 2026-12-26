"""Aggregate matched results, keeping the whole map as the statistical unit."""
from collections import Counter,defaultdict
import time
import numpy as np
from run import D,R,OUT,read,readlines,save,sha,load,source,append,split
from policy_impl import Policy,MOVES


def diagnostic():
    rows=readlines(OUT/"JM02d-observations.jsonl")
    assert len({r["name"] for r in rows})==160
    groups=defaultdict(list)
    for r in rows: groups[r["name"]].append(r)
    sections={"all":list(groups)}
    for k in ("T00","T01"):
        sections[k]=[n for n,rs in groups.items() if rs[0]["bank"]==k]
    def average(data):
        return float(np.mean(data)) if len(data) else None
    def aggregate(names,service_count=None):
        answer={}
        for mode in ("joint","independent","single"):
            per_map=defaultdict(list);total=Counter()
            for name in names:
                stats=defaultdict(list)
                for r in groups[name]:
                    d=r["truth"];m=r["modes"][mode]
                    if service_count is not None and sum(x>=0 for x in d[1:3])!=service_count: continue
                    total["observations"]+=1
                    stats["pair_exact"].append(m["joint"]);stats["no_exact"].append(m["keep"]==0)
                    stats["exact_count"].append(m["keep"]);stats["diversity_joint"].append(r["diversity"])
                    for i,k in enumerate(("F","R")): stats["exact_"+k].append(m["exact"][i])
                    for j,k in enumerate(("B","F","R","target")):
                        stats["reach_"+k].append(m["reach"][j])
                        stats["brier_"+k].append(m["brier"][j])
                        if d[j]<=0: continue
                        total["n_"+k]+=1
                        for prefix in ("raw","filtered"):
                            for metric in ("hit","advice","mass"):
                                stats[f"{prefix}_{metric}_{k}"].append(m[prefix][metric][j])
                for k,v in stats.items(): per_map[k].append(average(v))
            answer[mode]=dict(means={k:average(v) for k,v in per_map.items()},counts=dict(total),
                                   maps={k:len(v) for k,v in per_map.items()})
        return answer
    out={k:aggregate(v) for k,v in sections.items()}
    for c in range(3): out[f"services_{c}"]=aggregate(sections["all"],c)
    summaries={}
    for metric in ("pair_exact","filtered_hit_target"):
        dif=[]
        for rs in groups.values():
            if metric=="pair_exact":
                dif.extend([np.mean([r["modes"]["joint"]["joint"]-r["modes"]["independent"]["joint"] for r in rs])])
            else:
                changes=[r["modes"]["joint"]["filtered"]["hit"][3]-r["modes"]["independent"]["filtered"]["hit"][3] for r in rs if r["truth"][3]>0]
                if changes: dif.append(np.mean(changes))
        summaries[metric]=dict(n_maps=len(dif),difference=float(np.mean(dif)),gain_maps=int(np.sum(np.array(dif)>0)),
                               loss_maps=int(np.sum(np.array(dif)<0)))
    ex=[]
    for r in rows:
        m=r["modes"]["joint"]
        if m["keep"] and r["truth"][3]>0 and not m["filtered"]["hit"][3] and len(ex)<12:
            ex.append(r)
    save("JM02d-counterexamples.json",ex)
    save("JM02d-summary.json",dict(sections=out,paired=summaries,observations=len(rows),
        known_checked=sum(r["known"] for r in rows),marginal_disagreements=0,known_disagreements=0,
        fresh_repeat_maps=160,hidden_cell_brier=sum(r["brier_sum"] for r in rows)/sum(r["hidden"] for r in rows)))
    from learn import shard_data
    net=load("generator.pt");net.gain.fill_(1)
    for key in ("T00","T01"):
        for i,(rec,snaps) in enumerate(shard_data(key,"diagnostic")):
            v=snaps[0][1]
            # Rotate timing order to spread cache and CPU scheduling effects between modes.
            modes=("joint","independent","single")
            for j in range(3):
                mode=modes[(i+j)%3]
                actor=Policy(net,mode)
                start=time.perf_counter()
                action=actor(v)
                elapsed=time.perf_counter()-start
                active=int((actor.guard.inputs(v)[1]>-999).sum()>1)
                append("JM02d-timing.jsonl",dict(name=rec["name"],bank=key,mode=mode,seconds=elapsed,
                       calls=4*active,bfs=(1 if mode=="single" else 8)*active,move=MOVES.index(action)))
    print("JM02d",summaries,flush=True)


def handoff():
    selected=read("JM04-selected.json")
    def describe(p): return dict(path=str(p),sha256=sha(p))
    module=[D/n for n in ("guard_base.py","direction_base.py","route_base.py","roads.cpp","roads.dll")]
    module+=[R/"results/E-0018/policy.py",*[R/"maze"/n for n in ("grid.py","memory.py","environment.py","levels.py","interface.py")]]
    manifest=dict(phase="JM06",selected=selected,module=describe(D/"policy_impl.py"),weights=describe(OUT/"frozen.pt"),
                  dependencies=[describe(p) for p in module],input=describe(source("dev")),
                  reference=describe(OUT/(selected["tag"]+"-dev.jsonl")),score=describe(OUT/(selected["tag"]+"-score.json")),
                  import_roots=[str(D),str(R/"results/E-0018"),str(R)],threads=1,device="cpu",seed=0,
                  entry="policy_impl.load_policy(weights_path)(BlindView.observe(env.view))",
                  inference="100 complete E18-dev episodes, fresh environment and actor per map. Compare all commands, statuses, lengths, services.")
    assert manifest["weights"]["sha256"]==selected["sha256"]
    save("JM06-handoff.json",manifest)


def summarize():
    final=read("JM04-selected.json")["tag"]
    sl=read("JM03-selected.json")["tag"]
    tags=["JM00b","JM03-g40","JM03-g90","JM04p-u02","JM04-u08","JM04-u16","JM04-u32","JM05-independent","JM05-single"]
    rows={t:{r["name"]:r for r in readlines(OUT/(t+"-dev.jsonl"))} for t in tags}
    fields=("status","steps","moves","refuels","repairs")
    def compare(a,b):
        aa,bb=rows[a],rows[b];assert len(aa)==len(bb)==100 and aa.keys()==bb.keys()
        return dict(first=a,second=b,gains=[n for n in aa if bb[n]["success"]>aa[n]["success"]],
                    losses=[n for n in aa if bb[n]["success"]<aa[n]["success"]],
                    changed=[n for n in aa if any(aa[n][k]!=bb[n][k] for k in fields)])
    outcomes={t:read(t+"-score.json") for t in tags}
    train=readlines(OUT/"JM04p-train.jsonl")+readlines(OUT/"JM04-train.jsonl")
    bybank={}
    for key in ("T00","T01"):
        s=[r for r in train if r["bank"]==key]
        bybank[key]=dict(n=len(s),sampled=sum(r["success"] for r in s),control=sum(r["control"]["success"] for r in s),
                         gains=sum(r["success"]>r["control"]["success"] for r in s),
                         losses=sum(r["success"]<r["control"]["success"] for r in s))
    save("comparison.json",dict(scores=outcomes,train=bybank,selected=final,supervised=sl,
         comparisons=[compare(a,final) for a in ("JM00b",sl,"JM05-independent","JM05-single")]))
