"""Сверка фактической подачи фазы 79 и исходного пилота на одинаковых порогах."""
from collections import Counter
import json
from pathlib import Path
from protocol import read,digest
from service_skills_maps import OUT,ROOT,freeze,TYPES
from service_skills_margin import margins
from service_skills_report import measure

DIR=OUT/"margin-order"


def main():
    ctrl=read(OUT/"comparison-00.json")["points"]
    control=[p for p in ctrl if p["config"]["arm"]=="progressive"]
    ordered=[p["ordered"] for p in read(DIR/"complete.json")["results"]]
    pool=read(OUT/"train-pools.json")
    held={x["name"]:x for group in read(OUT/"validation.json").values() for x in group}
    kinds={x["task_id"]:k for k,group in pool.items() for x in group}
    train={x["task_id"]:x for group in pool.values() for x in group}
    witness=read(OUT/"witnesses.json")
    slack={tid:margins(x,witness[tid]) for tid,x in train.items() if kinds[tid] not in ("native","skip") and x["band"]==1}
    assert len(slack)==200
    output={}
    assert len(control)==len(ordered)==5
    for branch,series in (("control",control),("ordered",ordered)):
        sequence={k:[x["task_id"] for x in pool[k]] for k in TYPES}
        if branch=="ordered": sequence.update(read(DIR/"order.json"))
        results=[]
        prior=0
        seen=set()
        parent=ROOT/series[0]["folder"]
        log=list(map(json.loads,(parent.parent/"groups.jsonl").read_bytes().splitlines()))
        for i,p in enumerate(series):
            cfg=p["config"]
            assert cfg["budget"]==control[i]["config"]["budget"]
            f=ROOT/p["folder"]
            assert f.parent==parent.parent and p==read(f/"service-report.json")
            m=measure(f,p,held,kinds)
            assert all(control[i]["config"][k]==cfg[k] for k in
                       ("group","seed","method","source_weights","learning_rate","temperature","starts_per_batch"))
            n=cfg["prefix"]//5
            allowed={tid for k in TYPES for tid in [t for t in sequence[k] if train[t]["band"]==cfg["band"]][:n]}
            assert len(allowed)==cfg["prefix"]
            mandatory=Counter()
            for g in log[prior:p["groups"]]:
                tid=g["task"]
                if kinds[tid]=="native": continue
                assert tid in allowed
                if kinds[tid]=="skip": continue
                seen.add(tid)
                mandatory.update(n=1,zero=int(slack[tid]==0),slack=slack[tid],varied=int(g["varying"]),
                                 wins=g["wins"],no_success=int(not g["wins"]),retries=int(g["kind"]=="retry"))
            prior=p["groups"]
            m.update(exposed_required=len(seen),block=mandatory,level1=[p["service"]["1"][k]["qualified"] for k in TYPES])
            results.append(m)
            tr=m["training"]["all"]
            print(branch,m["budget"],m["dev"],sum(m["skills"]),sum(m["level1"]),m["level1"],m["validation"]["all"]["qualified"],
                  m["exposed_required"],mandatory["zero"],mandatory["n"],round(tr["reward"]/tr["rides"],4),flush=True)
        assert len(log)==prior
        output[branch]=results
    freeze(DIR/"report.json",dict(code=digest(Path(__file__)),reference=digest(OUT/"comparison-00.json"),
                                complete=digest(DIR/"complete.json"),results=output))


if __name__=="__main__":
    main()
