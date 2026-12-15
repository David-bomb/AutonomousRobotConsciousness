"""Freeze at most two of the preregistered early/late combinations on paired fit and pick finishes."""
import json
from prepare_wave3 import HERE, SURVEY, digest, encode, put


def read(split,count,i):
    folder=SURVEY/"action-search/composed"/split
    candidates=[(f,json.loads(f.read_bytes()).get(str(i))) for f in folder.glob(f"scores-{count}-*.json")]
    candidates=[(p,r) for p,r in candidates if r is not None]
    if not candidates:raise FileNotFoundError(f"{split} {count} option {i}")
    configs={tuple(r["parameters"]) for p,r in candidates};assert len(configs)==1
    p,r=candidates[0]
    records=[json.loads(f.read_bytes()) for f in folder.glob(f"*.{i}.json")]
    assert len({v["geometry"] for v in records})==count
    assert r["wins"]==sum(v["outcome"]=="SUCCESS" for v in records)
    return r["wins"],r["parameters"]


def main():
    plan=json.loads((HERE/"wave5-shortlist.json").read_bytes())
    reference=plan["reference"]
    baseline=read("fit",80,reference)[0],read("pick",100,reference)[0]
    ids=plan["initial_candidates_on_pick"]+[i for i in plan["additional_candidates"] if read("fit",80,i)[0]>=baseline[0]-1]
    stats={};eligible=[]
    for i in ids:
        fit,config=read("fit",80,i);pick,config2=read("pick",100,i);assert config==config2
        stats[str(i)]=dict(fit=fit,pick=pick,parameters=config)
        if pick>=baseline[1]:eligible.append((pick,fit,-i,i))
    best=[item[-1] for item in sorted(eligible,reverse=True)[:2]]
    sources=["composed.py","release_phase.py","path_model.py","rescue_model.py","risk_model.py","identity_policy.py",
             "identity_model.py","vector_policy.py","vector-actor.pt","branch-actor.pt","fork-risk.pt","rescue.pt","identity.pt",
             "path-pilot.pt","path-head.pt"]
    paths=[(SURVEY/n) if n!="release_phase.py" else HERE/"departure"/n for n in sources]
    spec=dict(plan=digest(HERE/"wave5-plan.json"),shortlist_rule=digest(HERE/"wave5-shortlist.json"),
        baseline=dict(fit=baseline[0],pick=baseline[1]),competitors=stats,candidates=best,
        source_hashes={p.relative_to(HERE).as_posix():digest(p) for p in paths})
    put(HERE/"wave5-candidates.json",encode(spec));print(spec["baseline"],stats,best,flush=True)


if __name__=="__main__":main()
