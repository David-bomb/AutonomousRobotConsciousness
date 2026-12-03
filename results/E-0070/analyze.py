"""Reconcile raw episode-level comparisons and training logs after the frozen runs."""
from collections import Counter
import json
from native import BANKS, HERE, RUNS, bank, lines, read, save, schedule, sha

DEV_PHASES=("DP01U","DP01C","DP01D","DP03D","DP03C","DP03U")
COMPARISONS=(("DP01U","DP01C"),("DP01U","DP01D"),("DP01C","DP01D"),("DP01D","DP03D"),
             ("DP03C","DP03D"),("DP03U","DP03D"),("DP01U","DP03D"),("DP01C","DP03C"),("DP01U","DP03U"))

def summarize(rr):
    counters=Counter()
    for r in rr:counters.update(r["diagnostics"])
    minimum=[r["min_drop"] for r in rr if r["min_drop"] is not None]
    return dict(n=len(rr),success=sum(r["success"] for r in rr),steps=sum(r["steps"] for r in rr),
        early=sum(r["early"] for r in rr),terminals=Counter(r["status"] for r in rr),
        refuels=sum(r["refuels"] for r in rr),repairs=sum(r["repairs"] for r in rr),diagnostics=counters,
        maps_with={k:sum(r["diagnostics"].get(k,0)>0 for r in rr) for k in ("repeat_state","repeat_cell","service_return","exception","hit","different_g05")},
        min_strict_drop=min(minimum,default=None))

def compare(a,b):
    return dict(gained=[n for n in a if b[n]["success"]>a[n]["success"]],
                lost=[n for n in a if b[n]["success"]<a[n]["success"]],
                identical=sum(a[n]["moves"]==b[n]["moves"] for n in a),
                resolved_repeat=[n for n in a if a[n]["diagnostics"]["repeat_state"] and not b[n]["diagnostics"]["repeat_state"]])

def main():
    dev=bank("dev");train=bank("train");jobs=schedule(train)
    expected={r["name"] for r in dev};variants={};tables={}
    for phase in DEV_PHASES:
        path=RUNS/phase/"episodes.jsonl"
        rr=lines(path)
        assert len(rr)==100 and {r["name"] for r in rr}==expected
        assert all(r["steps"]==len(r["moves"]) and set(r["moves"])<=set("01234567") for r in rr)
        table=summarize(rr)
        table["families"]={f:summarize([r for r in rr if r["family"]==f]) for f in sorted({r["family"] for r in rr})}
        table["sha256"]=sha(path)
        assert read(RUNS/phase/"summary.json")["episodes"]==table["sha256"]
        tables[phase]=table;variants[phase]={r["name"]:r for r in rr}
    pairs={a+"_"+b:compare(variants[a],variants[b]) for a,b in COMPARISONS}
    training=[];updates=[]
    for phase in ("DP02P","DP02T"):
        training+=lines(RUNS/phase/"episodes.jsonl");updates+=lines(RUNS/phase/"updates.jsonl")
    assert len(training)==400 and [u["update"] for u in updates]==list(range(1,41))
    expected_jobs=[(u,n,s) for u,block in enumerate(jobs,1) for n,s in block]
    assert [(r["update"],r["sampled"]["name"],r["seed"]) for r in training]==expected_jobs
    for r in training:
        a,b=r["sampled"],r["control"]
        assert a["name"]==b["name"] and abs(a["reward"]-b["reward"]-r["advantage"])<1e-10
        assert a["steps"]==len(a["moves"]) and b["steps"]==len(b["moves"])
        for t in (a,b):
            reward=t["success"]+.12*max(-1,min(1,(t["d_start"]-t["d_end"])/max(1,t["d_start"])))-.0005*min(t["steps"],200)
            assert abs(reward-t["reward"])<1e-10
    fit=dict(pairs=len(training),unique_maps=len({r["sampled"]["name"] for r in training}),
        first=updates[0],updates=len(updates),positive_gradients=sum(m["gradient"]>0 for m in updates),
        changed_probability_updates=sum(m["changed_prob"]>0 for m in updates),
        peak=max(m["peak"] for m in updates),max_error=max(m["cpu_cuda_error"] for m in updates),
        decisions=sum(m["decisions"] for m in updates),sampled=summarize([r["sampled"] for r in training]),
        control=summarize([r["control"] for r in training]))
    save(HERE/"results.json",dict(math=read(RUNS/"DP00/summary.json"),training=fit,dev=tables,paired=pairs,
         freeze=read(HERE/"freeze.json"),banks={k:v[1] for k,v in BANKS.items()}))
    print("Scores",[(k,v["success"]) for k,v in tables.items()])
    print("Training",fit["pairs"],fit["sampled"]["steps"],fit["control"]["steps"],fit["peak"])
if __name__=="__main__":main()
