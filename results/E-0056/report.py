"""Map-balanced diagnostic and full per-map route comparisons."""
from collections import Counter,defaultdict
import numpy as np
from run import OUT,D,R,rows,read,save,sha,source


def diagnostic():
    rr=rows(OUT/"DS02d-observations.jsonl")
    groups=defaultdict(list)
    for r in rr:groups[r["name"]].append(r)
    assert len(groups)==160
    modes=("joint","masked","separate","raw")
    def mean_map(data):
        vals=[np.mean(v) for v in data.values() if v]
        return dict(maps=len(vals),n=sum(len(v) for v in data.values()),mean=float(np.mean(vals)) if vals else None)
    def section(names):
        dst=defaultdict(lambda:defaultdict(list))
        for name in names:
            for r in groups[name]:
                def record(k,v):dst[k][name].append(v)
                no_raw=not r["raw_joint"]
                record("sat",r["status"]==1);record("raw_sat",not no_raw);record("no_raw",no_raw)
                record("nodes",r["nodes"]);record("bfs",r["bfs"]);record("worlds",r["pool"])
                record("exact_worlds",r["joint"]);record("unknown",r["status"]==2)
                if no_raw:record("recovery_given_no_raw",r["status"]==1)
                if r["min_edits"] is not None:record("minimum_edits",r["min_edits"])
                for j,k in enumerate(("B","F","R","target")):
                    if r["lengths"][j]<=0:continue
                    excess=j in (1,2) and r["lower"][j-1]>=0 and r["lengths"][j]>r["lower"][j-1]
                    slices=[k]
                    if j in (1,2):slices+=["FR"]
                    if excess:slices+=["excess_"+k,"excess_FR"]
                    if no_raw:slices+=["no_raw_"+k]
                    for mode in modes:
                        m=r["modes"][mode];common=m["common"][j]
                        for domain in slices:
                            base=mode+"_"+domain+"_"
                            record(base+"hit",m["hit"][j]);record(base+"mass",m["mass"][j])
                            record(base+"advice",m["move"][j]>=0);record(base+"reach",m["reach"][j])
                            record(base+"choices",m["n_moves"][j]);record(base+"consensus",common!=0)
                            if m["move"][j]>=0:record(base+"entropy_if_advice",m["entropy"][j])
                            if common:record(base+"consensus_precision",bool((common & -common)&r["truth"][j]))
        return {k:mean_map(v) for k,v in dst.items()}
    names=list(groups)
    fam={n:groups[n][0]["family"] for n in names}
    sectors={"all":section(names),**{f:section([n for n in names if fam[n]==f]) for f in sorted(set(fam.values()))}}
    proofs=Counter();snapshots=Counter();mass=Counter();exact=Counter()
    for r in rr:
        for q in r["forced"]:proofs[f'{q["answer"]}_true{int(q["true_first"])}']+=1
        snapshots[r["status"]]+=1;mass[r["changed_mass"]]+=1
        if not r["raw_joint"]:exact[r["status"]==1]+=1
    save("DS02d-summary.json",dict(maps=160,snapshots=len(rr),known_checked=sum(r["known"] for r in rr),
         statuses=dict(snapshots),proofs=dict(proofs),changed_mass=mass[True],no_raw=sum(exact.values()),
         recovered=exact[True],fresh_repeat=160,sections=sectors))


def handoff():
    selected=read("DS03-selected.json")
    def desc(p):return dict(path=str(p),sha256=sha(p))
    sources=[D/n for n in ("proposals.py","guard_base.py","direction_base.py","route_base.py","solver.cpp","solver.dll")]
    sources+=[R/"results/E-0018/policy.py",*[R/"maze"/n for n in ("environment.py","grid.py","interface.py","levels.py","memory.py")]]
    manifest=dict(phase="DS05",selected=selected,module=desc(D/"policy_impl.py"),weights=desc(OUT/"frozen.pt"),
        dependencies=[desc(p) for p in sources],input=desc(source("dev")),
        reference=desc(OUT/(selected["tag"]+"-dev.jsonl")),score=desc(OUT/(selected["tag"]+"-score.json")),
        import_roots=[str(D),str(R/"results/E-0018"),str(R)],threads=1,device="cpu",seed=0,
        entry="policy_impl.load_policy(weights_path)(BlindView.observe(env.view))",
        inference="Joint; 100 complete E18-dev episodes, fresh environment and actor per map. Compare commands, statuses, lengths, services.")
    assert manifest["weights"]["sha256"]==selected["sha256"]
    save("DS05-handoff.json",manifest)


def summarize():
    final=read("DS03-selected.json")["tag"];sl=read("DS02s-r1-selected.json")["tag"]
    tags=["DS00","DS02s-r1-g40","DS02s-r1-g90","DS03p-u02","DS03-u08","DS03-u16","DS03-u24","DS04-masked","DS04-separate","DS04-raw"]
    scores={t:read(t+"-score.json") for t in tags}
    data={t:{a["name"]:a for a in rows(OUT/(t+"-dev.jsonl"))} for t in tags}
    def pair(t):
        a,b=data[t],data[final];assert len(a)==100 and a.keys()==b.keys()
        return dict(control=t,gains=[n for n in a if b[n]["success"]>a[n]["success"]],
                    losses=[n for n in a if b[n]["success"]<a[n]["success"]],changed=[n for n in a if a[n]["moves"]!=b[n]["moves"]])
    train=rows(OUT/"DS03p-train.jsonl")+rows(OUT/"DS03-train.jsonl")
    assert len(train)==len({v["name"] for v in train})==384 and all(v["bank"]=="T01" for v in train)
    save("comparison.json",dict(selected=final,supervised=sl,scores=scores,
        train=dict(n=len(train),sampled=sum(v["success"] for v in train),control=sum(v["control"]["success"] for v in train),
                   gains=sum(v["success"]>v["control"]["success"] for v in train),losses=sum(v["success"]<v["control"]["success"] for v in train)),
        paired=[pair(t) for t in ("DS00",sl,"DS04-masked","DS04-separate","DS04-raw")]))
