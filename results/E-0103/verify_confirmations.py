"""Независимый пересчёт длинных пар и фактической добавочной стоимости продолжений."""
from pathlib import Path
import json

from family_report import HERE, audit, read, sha

def wins(folder, bank, expected, weights):
    rides=read(folder/bank/"rides.json")
    plan=read(folder/bank/"plan.json")
    assert plan["greedy"] and plan["weights"]==weights
    assert len(rides)==len(plan["ids"])==len(expected)==100
    assert set(plan["ids"])=={r["name"] for r in rides}==expected
    assert all(r["success"]==(r["status"]=="SUCCESS") for r in rides)
    return {r["name"] for r in rides if (r["success"] if bank=="dev" else r["qualified"])}

def main():
    matrix=read(HERE/"matrix-verification.json")
    queue=read(HERE/"confirmation-queue.json")
    reg=read(HERE/"registration.json")
    chosen=matrix["short_winners"]
    models={(c["origin"],m,c["group"],seed)
            for c in chosen.values() for m in (c["method"],"grpo") for seed in reg["seeds"]}
    assert len(queue)==len(models)==12
    assert models=={(c["origin"],c["method"],c["group"],c["seed"]) for c in queue}
    ids={}
    for bank,path in (("dev","E-0018/data/dev.jsonl"),("stage","E-0095/data/stage.jsonl")):
        ids[bank]={json.loads(line)["name"] for line in (HERE.parent/path).read_bytes().splitlines()}
    results={}
    total=matrix["commands"]
    episodes=matrix["training_episodes"]
    for cfg in queue:
        o,m,g,seed=cfg["origin"],cfg["method"],cfg["group"],cfg["seed"]
        parent=HERE/"runs"/f"{m}-g{g}-{o}-s{seed}"
        run=parent/str(cfg["budget"])
        summary=read(run/"summary.json")
        assert cfg==summary["config"] and cfg["budget"]==reg["long"]
        details=audit(run)
        weight=sha(run/"weights.pt")
        assert summary["weights"]==weight
        dev=wins(run,"dev",ids["dev"],weight)
        stage=wins(run,"stage",ids["stage"],weight)
        assert len(dev)==summary["dev"] and len(stage)==summary["stage"]
        short=parent/str(reg["short"])/"summary.json"
        prior=read(short) if short.exists() else None
        total+=summary["commands"]-(prior["commands"] if prior else 0)
        episodes+=details["train"]["rides"]-(read(short.parent/"tape-audit.json")["train"]["rides"] if prior else 0)
        results[o,m,seed]=dict(dev=sorted(dev), stage=len(stage), commands=summary["commands"], weights=weight,
                               prior_commands=prior["commands"] if prior else 0)
    rows=[]
    for o,c in chosen.items():
        for seed in reg["seeds"]:
            trial,base=(results[o,m,seed] for m in (c["method"],"grpo"))
            a,b=set(trial["dev"]),set(base["dev"])
            rows.append(dict(origin=o,method=c["method"],group=c["group"],seed=seed,dev=[len(a),len(b)],
                             stage=[trial["stage"],base["stage"]],trial_only=sorted(a-b),base_only=sorted(b-a),
                             commands=[trial["commands"],base["commands"]],weights=[trial["weights"],base["weights"]]))
    report=dict(registration=sha(HERE/"confirmation-queue.json"),pairs=rows,training_commands_including_short=total,
                training_episodes_including_short=episodes,dev_episodes_including_short=100*(len(queue)+matrix["n"]),
                stage_episodes_including_short=100*(len(queue)+matrix["n"]))
    path=HERE/"confirmation-verification.json"
    if path.exists():
        assert read(path)==report
    else:
        path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print([(r["origin"],r["seed"],r["dev"],r["stage"]) for r in rows],total,episodes,flush=True)

if __name__=="__main__":
    main()
