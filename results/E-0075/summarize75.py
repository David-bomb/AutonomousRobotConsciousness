"""Freeze the six registered development trajectories and their paired outcomes."""
from collections import Counter
import json
from data75 import HERE,ROOT,RUNS,read,sha,write
from summarize73 import compare,lines

def coverage(rr):
    obs=[v for r in rr for v in r["belief"]]
    return dict(eligible_steps=len(obs),positive=sum(v[2] for v in obs),sum_ess=sum(v[3] for v in obs),
        no_positive=sum(v[2]==0 for v in obs),fallback_steps=sum(r["fallback_steps"] for r in rr),
        fallback_changed=sum(r["fallback_changed"] for r in rr),reasons=dict(sum((Counter(r["reasons"]) for r in rr),Counter())),
        search=dict(sum((Counter(r["search"]) for r in rr),Counter())))
def main():
    out=RUNS/"DP03";selection=read(out/"result.json");phys={};data={};plan={}
    for arm in "RP":
        folder=RUNS/f"DP02t-{arm}";rr=lines(folder/"episodes.jsonl");tr=read(folder/"result.json");plan[arm]=[r["name"] for r in rr]
        assert len(rr)==len(set(plan[arm]))==tr["N"]
        phys[arm]=dict(train=dict(**tr,coverage=coverage(rr)),dev={})
        for snap in ("initial","half","final"):
            key=arm+"-"+snap;rr=lines(out/(key+".jsonl"));assert len(rr)==100
            data[key]=rr
            fam={f:sum(v["success"] for v in rr if v["family"]==f) for f in sorted({v["family"] for v in rr})}
            s=selection["candidates"][key];assert sum(fam.values())==s["success"]
            phys[arm]["dev"][snap]=dict(**s,family=fam,coverage=coverage(rr))
    assert plan["R"]==plan["P"] and sha(RUNS/"DP02t-R/initial.pt")==sha(RUNS/"DP02t-P/initial.pt")
    pairs={k:compare(data[a],data[b]) for k,a,b in (("after_P_minus_R","P-final","R-final"),
           ("before_P_minus_R","P-initial","R-initial"),("P_change","P-final","P-initial"),("R_change","R-final","R-initial"))}
    write(out/"pairs.json",pairs)
    m=dict(physical=phys,selection=selection,paired={k:{i:v[i] for i in ("gained","lost","changed")} for k,v in pairs.items()},
        inference=read(RUNS/"DP01t/result.json"),time_K=read(RUNS/"DP01p/result.json")["time_K"],
        dp00=read(RUNS/"DP00/result.json")["max_error"],dp00s=read(RUNS/"DP00s/result.json")["max_error"])
    write(HERE/"metrics.json",m)
    paths={p for p in RUNS.rglob("*") if p.is_file()}
    paths.update(p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py",".md",".json") and p.name not in ("handoff.json","results.md","completion.json"))
    paths.update(HERE.parent/"E-0073"/n for n in ("actor73.py","data73.py","native73.py","sampler.py","growth.cpp","growth73.dll","summarize73.py"))
    paths.update([HERE.parent/"E-0038/exits.py",HERE.parent/"E-0065/tree.py",HERE.parent/"E-0065/policy_impl.py",
        HERE.parent/"E-0021/conditional/runs/G05-u12.pt",HERE.parent/"E-0018/policy.py"])
    paths.update((HERE.parent/"E-0021/conditional/guarded").glob("*.py"));paths.update((ROOT/"maze").glob("*.py"))
    best=selection["selected"]
    write(HERE/"handoff.json",dict(experiment="E-0075",selected=best,sha=selection["sha"],arm="P",K=8,
        weights="results/E-0075/runs/DP03/selected.pt",reference=f"results/E-0075/runs/DP03/P-{best}.jsonl",
        entry="results/E-0075/actor75.py:load_policy",dev="results/E-0018/data/dev.jsonl",
        dev_sha="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        actor_input="nine E18 BlindView fields; fresh native environment and fresh Policy per map",
        files={str(p.relative_to(ROOT).as_posix()):sha(p) for p in sorted(paths)}))
    print("Selected",best,selection["sha"],len(paths))
if __name__=="__main__":main()
