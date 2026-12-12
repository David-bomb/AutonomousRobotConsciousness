"""Пересчёт основной матрицы из индивидуальных поездок, включая отброшенные группы."""
import json
from pathlib import Path

from family_report import audit, read, sha

HERE=Path(__file__).resolve().parent


def verify():
    reg=read(HERE/"registration.json")
    queue=read(HERE/"queue.json")
    expected={(m,g,o) for g in (16,32,4) for m in (("grpo",) if g==4 else ("grpo","llds","sapo","gspo","dcpo","dapo"))
              for o in ("scratch","grpo","sarsa")}
    assert len(queue)==len(expected)==39
    assert {(c["method"],c["group"],c["origin"]) for c in queue}==expected
    pools=read(HERE/"train-pools.json")
    allowed={r["task_id"]:r for pool in pools.values() for r in pool}
    dev=HERE.parent/"E-0018/data/dev.jsonl"
    stage=HERE.parent/"E-0095/data/stage.jsonl"
    assert sha(dev)==read(HERE/"data-check.json")["dev"]
    ids={label:{json.loads(line)["name"] for line in p.read_bytes().splitlines()} for label,p in (("dev",dev),("stage",stage))}
    assert all(len(s)==100 for s in ids.values()) and not ids["stage"] & ids["dev"]
    summary=[]
    for cfg in queue:
        assert cfg["budget"]==reg["short"] and cfg["seed"]==reg["seeds"][0]
        m,g,o=cfg["method"],cfg["group"],cfg["origin"]
        folder=HERE/"runs"/f"{m}-g{g}-{o}-s{cfg['seed']}"/str(cfg["budget"])
        value=read(folder/"summary.json")
        assert value["config"]==cfg
        weights=sha(folder/"weights.pt")
        assert weights==value["weights"]
        for label in ids:
            eval_dir=folder/label
            rides=read(eval_dir/"rides.json")
            plan=read(eval_dir/"plan.json")
            assert plan["weights"]==weights and plan["greedy"] and set(plan["ids"])==ids[label]
            assert len(rides)==len(plan["ids"])==100 and {r["name"] for r in rides}==ids[label]
            for r in rides:
                assert r["success"]==(r["status"]=="SUCCESS") and len(r["commands"])==r["steps"]
                assert all(ch in "01234567" for ch in r["commands"])
                if r["success"]:
                    assert .85-1e-8<=r["actual_return"]<=1.
                else:
                    assert r["actual_return"]==0.
            score=sum(r["status"]=="SUCCESS" for r in rides) if label=="dev" else sum(r["qualified"] for r in rides)
            assert score==value[label]
        details=audit(folder)
        commands=0
        with (folder.parent/"groups.jsonl").open(encoding="utf-8") as stream:
            for i,line in enumerate(stream,1):
                group=json.loads(line)
                rows=group["rides"]
                assert group["task"] in allowed and i==group["group"] and len(rows)==g
                assert all("train" in r["name"] and r["name"] not in ids["stage"]|ids["dev"] for r in rows)
                assert all(r["shortest"]==allowed[group["task"]]["feasible_length"] for r in rows)
                returns=[r["actual_return"] for r in rows]
                wins=sum(r["status"]=="SUCCESS" for r in rows)
                assert wins==group["wins"] and group["varying"]==(min(returns)!=max(returns))
                assert group["accepted"]==(m!="dapo" or 0<wins<g)
                before=commands
                commands+=sum(r["steps"] for r in rows)
                if commands>=cfg["budget"]:
                    break
        assert before<cfg["budget"]<=commands==value["commands"]
        summary.append(dict(method=m,group=g,origin=o,dev=value["dev"],stage=value["stage"],bumps=value["bumps"],
                            commands=commands,updates=value["updates"],episodes=details["train"]["rides"],weights=weights))
    winners={}
    for o in ("scratch","grpo","sarsa"):
        options=[r for r in summary if r["origin"]==o and r["method"]!="grpo"]
        winners[o]=min(options,key=lambda r:(-r["dev"],-r["stage"],r["bumps"]))
    result=dict(n=len(summary),dev_evaluations=len(summary)*100,stage_evaluations=len(summary)*100,
                commands=sum(r["commands"] for r in summary),training_episodes=sum(r["episodes"] for r in summary),
                best_dev=max(r["dev"] for r in summary),short_winners=winners,rows=summary,queue=sha(HERE/"queue.json"))
    path=HERE/"matrix-verification.json"
    if path.exists():
        assert read(path)==result
    else:
        path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print({k:v for k,v in result.items() if k not in ("rows","short_winners")},flush=True)


if __name__=="__main__":
    verify()
