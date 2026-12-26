"""Влияет ли одна связь от клетки окна на финиш. Отбор использует только учебные поездки."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy, ONLINE
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core
import service_onecolumn49 as prior

OUT=HERE/"windowcolumn49"
PREVIOUS="shorttiming49"
ACTOR=prior.ACTOR
CELLS={"side":(1,3,5,7),"corner":(0,2,6,8)}
NAMES={"wall":1,"floor":2,"fuel":5,"repair":6}
GROUPS={name+place:[552+7*i+k for i in cells] for name,k in NAMES.items() for place,cells in CELLS.items()}
COLUMNS=[c for values in GROUPS.values()for c in values]


def register():
    root=HERE/"onecolumn49"
    spec=course.phase_sources(root/"registration.json")
    assert spec["driver"]==digest(HERE/"service_onecolumn49.py")
    assert all(digest(HERE/f)==h for f,h in spec["code"].items())
    assert spec["weights"]==digest(ACTOR/"weights.pt") and spec["bank"]==digest(prior.BANK/"result.json")
    assert spec["train"]==digest(FOLDER/"train.json") and spec["held"]==digest(FOLDER/"probe.json")
    assert spec["skills_val"]==digest(core.SKILLS/"validation.json")
    spec["code"]["service_onecolumn49.py"]=spec["driver"]
    spec.update(driver=digest(Path(__file__)),features=COLUMNS,groups=GROUPS,prior=digest(root/"registration.json"),
        design="Extend the phase 220 native first-deviation training search to the visible neighbors. "
        "Test a single first-layer connection per feature among 128 units. Distinguish wall, floor, "
        "fuel and repair in an orthogonal or diagonal neighbor. No center. Rank individual cells "
        "within each group by fit reward, wins, fewer losses, fewer changes, smaller absolute shift. "
        "Two retention modes as in 220. Keep one top per group and combinations by type and visibility. "
        "Require strict preservation on the full joint proposal in the protected mode. Include direct. "
        "Unlike a previous action, a neighbor can affect step one. Verify predictions on all train states, "
        "and all commands on inactive features. Continue all distinct policies by GRPO under phase 220 rules.")
    course.register(OUT/"registration.json",spec)


def exact(z,edits):
    net=z["net"]
    w=net.head[0].weight
    base=w.clone()
    try:
        prior.apply(net,edits)
        q=net.head(z["x"])
        if edits:
            cols=[v[0]for v in edits]
            inactive=(z["x"][:,cols]==0).all(1)
            assert torch.equal(q[inactive],z["q"][inactive])
            diff=w!=base
            for c,u,d in edits:diff[u,c]=False
            assert not diff.any()
        else:assert torch.equal(q,z["q"])
        return prior.rates(z,z,q[None])[0].tolist()
    finally:
        w.copy_(base)


def choose(z,screens):
    scores={}
    proposed={"direct":[]}
    ranking={}
    for mode in prior.MODES:
        best={}
        for g,cols in GROUPS.items():
            items=[screens[c][mode] for c in cols if screens[c][mode]]
            scored=[(exact(z,[e]),e)for e in items]
            scored.sort(key=lambda t:(t[0][:4],-abs(t[1][2])),reverse=True)
            ranking[mode+g]=scored
            if scored:best[g]=scored[0][1]
        combos={name:[name] for name in GROUPS}
        for name in NAMES:combos[name]=[k for k in GROUPS if k.startswith(name)]
        combos.update(terrain=[k for k in GROUPS if k.startswith(("wall","floor"))],
            stations=[k for k in GROUPS if k.startswith(("fuel","repair"))],all=list(GROUPS))
        for name,groups in combos.items():
            edits=[best[g]for g in groups if g in best]
            if not edits:continue
            score=exact(z,edits)
            scores[mode+name]=score
            if mode=="safe" and score[5]!=0:continue
            proposed[mode+name]=edits
    return proposed,scores,ranking


@torch.inference_mode()
def nominate():
    z=prior.data("cuda")
    screens={c:prior.screen(z,c)for c in COLUMNS}
    proposed,scores,ranking=choose(z,screens)
    distinct={}
    aliases={}
    for key,edits in proposed.items():
        name=distinct.setdefault(tuple(tuple(p)for p in edits),key)
        aliases[key]=name
    course.register(OUT/"screening.json",dict(registration=digest(OUT/"registration.json"),proposed=proposed,
        aliases=aliases,ranking=ranking,joint=scores,screens={str(c):digest(OUT/"screens"/f"{c}.json")for c in COLUMNS}))
    results=[]
    for arm in distinct.values():
        edits=proposed[arm]
        predicted=exact(z,edits)
        if arm.startswith("safe"):assert predicted[5]==0
        folder=OUT/arm/"0"
        net=policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
        prior.apply(net,edits)
        cfg=dict(arm=arm,budget=0,synthesis=edits,first_change=predicted,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s=head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=edits,
            first_change=predicted,**service(folder),**{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


if __name__=="__main__":
    assert len(set(COLUMNS))==len(COLUMNS)==32 and not set(COLUMNS)&set(range(580,587))
    with patch.multiple(prior,OUT=OUT,PREVIOUS=PREVIOUS,COLUMNS=COLUMNS,register=register,exact=exact):
        if sys.argv[1:]==["--check"]:prior.check()
        elif not sys.argv[1:]:
            with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):core.main()
        else:raise SystemExit("Use --check or no arguments")
