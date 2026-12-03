"""Summarize already collected runs and freeze the replay handoff; no episodes."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from data73 import HERE,ROOT,RUNS,read,sha,write

def lines(p):return [json.loads(row) for row in p.read_bytes().splitlines()]
def compare(left,right):
    assert [r["name"] for r in left]==[r["name"] for r in right]
    pairs=[]
    for a,b in zip(left,right):
        change=a["success"]-b["success"]
        if change or a["moves"]!=b["moves"]:
            pairs.append(dict(name=a["name"],family=a["family"],change=change,
                    left_status=a["status"],right_status=b["status"],left_steps=a["steps"],right_steps=b["steps"]))
    return dict(gained=sum(r["change"]>0 for r in pairs),lost=sum(r["change"]<0 for r in pairs),changed=len(pairs),pairs=pairs)
def coverage(rr):
    reasons=sum((Counter(r["reasons"]) for r in rr),Counter())
    obs=[v for r in rr for v in r["belief"]]
    return dict(fallback_steps=sum(r["fallback_steps"] for r in rr),fallback_changed=sum(r["fallback_changed"] for r in rr),
        reasons=dict(reasons),sample_steps=reasons["sample"],extinct_steps=reasons["extinct"],
        weighted_by_action=True,one_ancestor=sum(v[7]==1 for v in obs),
        median_ess=float(np.median([v[6] for v in obs])) if obs else None,
        median_resamples=float(np.median([v[4] for v in obs])) if obs else None)
def main():
    out=RUNS/"CG03";select=read(out/"result.json");best=select["selected"];metric={}
    data={}
    for arm in "UG":
        tr=RUNS/f"CG02t-{arm}";rr=lines(tr/"episodes.jsonl");updates=lines(tr/"updates.jsonl");info=read(tr/"result.json")
        assert len(rr)==len({r["name"] for r in rr})==info["N"] and len(updates)==info["N"]//8
        metric[arm]=dict(train=dict(**info,coverage=coverage(rr),distinct=len({r["name"] for r in rr})),dev={})
        for snap in ("initial","half","final"):
            key=arm+"-"+snap;rr=lines(out/(key+".jsonl"));assert len(rr)==100
            data[key]=rr
            fam={f:sum(v["success"] for v in rr if v["family"]==f) for f in sorted({v["family"] for v in rr})}
            assert sum(fam.values())==select["candidates"][key]["success"]
            metric[arm]["dev"][snap]=dict(**select["candidates"][key],family=fam,coverage=coverage(rr))
    plan=lambda a:[r["name"] for r in lines(RUNS/f"CG02t-{a}/episodes.jsonl")]
    assert plan("G")==plan("U")
    assert sha(RUNS/"CG02t-G/initial.pt")==sha(RUNS/"CG02t-U/initial.pt")
    pairs={k:compare(data[a],data[b]) for k,a,b in (("after_G_minus_U","G-final","U-final"),
        ("before_G_minus_U","G-initial","U-initial"),("G_change","G-final","G-initial"),("U_change","U-final","U-initial"))}
    write(out/"pairs.json",pairs)
    summary=dict(physical=metric,paired={k:{i:v[i] for i in ("gained","lost","changed")} for k,v in pairs.items()},
        selection=select,panel=read(RUNS/"CG01/result.json"),CG00_max_error=read(RUNS/"CG00/result.json")["maximum_error"])
    write(HERE/"metrics.json",summary)
    paths={p for p in RUNS.rglob("*") if p.is_file()}
    paths.update(p for p in HERE.iterdir() if p.is_file() and p.suffix in (".cpp",".dll",".py",".cmd",".md",".json") and p.name not in ("handoff.json","results.md","completion.json"))
    paths.update([HERE.parent/"E-0038/exits.py",HERE.parent/"E-0065/tree.py",HERE.parent/"E-0065/policy_impl.py",
        HERE.parent/"E-0021/conditional/runs/G05-u12.pt",HERE.parent/"E-0018/policy.py",HERE.parent/"E-0018/data/generate.py"])
    paths.update((HERE.parent/"E-0021/conditional/guarded").glob("*.py"))
    paths.update((ROOT/"maze").glob("*.py"))
    manifest=dict(experiment="E-0073",selected=best,sha=select["sha"],arm="G",K=8,
        weights="results/E-0073/runs/CG03/selected.pt",reference=f"results/E-0073/runs/CG03/G-{best}.jsonl",
        entry="results/E-0073/actor73.py:load_policy",dev="results/E-0018/data/dev.jsonl",
        dev_sha="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        actor_input="nine fields E18 BlindView; fresh actor and native environment per map",
        files={str(p.relative_to(ROOT).as_posix()):sha(p) for p in sorted(paths)})
    write(HERE/"handoff.json",manifest)
    print("Selected",best,select["sha"],"files",len(paths))
if __name__=="__main__":main()
