"""Проверка одинаковых стартов, возвратов и закрепления навыка при G4/16/32."""
from collections import Counter
import json
from itertools import product
from pathlib import Path
import sys

import torch
from protocol import HERE, SEED, digest, read, course
from frontier_data import FOLDER
from service_recalltransfer195 import measure, stats
from service_requiredtransfer194 import verify_tape
from service_grouprecall49 import OUT as A, WEIGHTS, STEPS, GROUPS, SEEDS
from service_recall176 import OUT as B, PARENTS


def register(n):
    phase, actors, script = {197:(A, WEIGHTS, "service_grouprecall49.py"),
                             201:(B, PARENTS, "service_recall176.py")}[n]
    root = HERE/f"group-retention{n}"
    reg = read(phase/"registration.json")
    assert reg["train"] == digest(FOLDER/"train.json") and reg["driver"] == digest(HERE/script)
    assert reg["weights"] == {k:digest(f/"weights.pt") for k,f in actors.items()}
    for key in ("orders","selection"):
        assert reg[key] == digest(phase/f"{key}.json")
    assert reg["groups"] == list(GROUPS) == [4,16,32] and list(STEPS) == [16,32] and reg["planned_groups"] == list(STEPS)
    assert reg["starts"] == 16 and reg["epochs"] == 2 and list(SEEDS) == [SEED,SEED+1]
    bank = {p["task_id"]:p for p in read(FOLDER/"train.json")["native"]}
    assert len(bank) == 960 and all("train" in p["name"] for p in bank.values())
    selection = read(phase/"selection.json")
    orders = read(phase/"orders.json")
    assert set(actors) == set(selection)
    for seed in SEEDS:
        for actor in actors:
            seq = orders[str(seed)][actor]
            assert len(seq) == STEPS[-1] and len({t for t,k in seq[:16]}) == 16
            assert all(k == ("old","both")[i%2] and t in selection[actor][k] and t in bank for i,(t,k) in enumerate(seq))
            assert set(selection[actor]["old"]) <= {t for t,k in seq}
        if n == 201:
            assert len({str(s) for s in orders[str(seed)].values()}) == 1
    course.register(root/"registration.json",dict(code=digest(Path(__file__)), phase=n, training=digest(phase/"registration.json"),
        replay=digest(HERE/"service_requiredtransfer194.py"), helpers=digest(HERE/"service_recalltransfer195.py"),
        collect=digest(HERE/"retry_candidates.py"), train=reg["train"], groups=GROUPS, seeds=SEEDS, actors=reg["weights"],
        design="Same matched train tasks and update counts for three group widths. Verify every physical command "
               "of sampled train rides. Evaluate frozen parents and final policies on all old losses and the "
               "union of shown retained wins by parent, with both seeds. No gradient updates. Report successes "
               "during exploration, recovered cases under greedy policy, and losses on retained wins. "
               "Use only existing stage and dev scores from both checkpoints."))
    return phase, actors, root, bank, selection, orders


def verify(branch, tape, bank, order, width):
    hits, sampled = set(), {k:Counter() for k in ("old","both")}
    spent = Counter()
    assert len(tape) == 32
    for i, (raw, (task,kind)) in enumerate(zip(tape, order, strict=True),1):
        g=json.loads(raw)
        assert i == g["group"] and (task,kind) == (g["task"],g["kind"])
        assert g["updates"] == (i//16)*32 and g["accepted"] and len(g["rides"]) == width
        assert sum(t["success"] for t in g["rides"]) == g["wins"]
        if g["wins"]:
            hits.add(task)
        returns = []
        for t in g["rides"]:
            assert t["name"] == bank[task]["name"]
            verify_tape(bank[task],t)
            returns.append(t["actual_return"])
            sampled[kind].update(n=1,wins=t["success"],reward=t["actual_return"],commands=t["steps"])
            spent["commands"] += t["steps"]
        assert spent["commands"] == g["commands"] and (min(returns)!=max(returns)) == g["varying"]
        spent.update(groups=1, empty=not g["wins"], varied=g["varying"])
        if i in branch:
            assert g["commands"] == branch[i]["commands"] and g["updates"] == branch[i]["updates"]
    return sampled,hits,spent


def folder(phase, p):
    assert p["origin"]=="grouprecall49-"+p["parent"]
    name=f'grpo-g{p["group"]}-{p["origin"]}-s{p["seed"]}-{phase.name}'
    root=HERE/"runs"/name/str(p["budget"])
    s=read(root/"summary.json")
    cfg=s["config"]
    assert cfg["group_plan"] == digest(phase/"registration.json") and cfg["course"] == phase.name
    assert all(cfg[k]==p[k] for k in ("parent","group","seed","planned_groups","budget","origin"))
    assert all(s[k]==p[k] for k in ("dev","weights","stage","commands","updates"))
    assert cfg["source_weights"] == read(phase/"registration.json")["weights"][p["parent"]]
    assert p["commands"]==p["budget"] and p["updates"]==2*p["planned_groups"]
    assert s["weights"]==digest(root/"weights.pt")
    return root


@torch.inference_mode()
def main(n, check):
    torch.set_num_threads(1)
    phase,actors,root,bank,selection,orders=register(n)
    if check:
        print(n,"checked",len(actors),"parents",len(SEEDS),"seeds",GROUPS)
        return
    result=read(phase/"complete.json")
    assert result["registration"]==digest(phase/"registration.json")
    allpoints=result["outcomes"]+result["repeat"]
    index={(p["parent"],p["seed"],p["group"],p["planned_groups"]):p for p in allpoints}
    assert set(index)==set(product(actors,SEEDS,GROUPS,STEPS)) and len(index)==len(allpoints)
    outputs=[]
    for actor, source in actors.items():
        choices={k: set(t for s in SEEDS for t,b in orders[str(s)][actor] if k==b) for k in ("old","both")}
        assert choices["old"] == set(selection[actor]["old"]) and choices["both"]<=set(selection[actor]["both"])
        rows=[v for t,v in bank.items() if t in choices["old"]|choices["both"]]
        before=measure(source,digest(source/"weights.pt"),rows,root/f"{actor}.json")
        for k,tasks in choices.items():
            assert all(bool(before[t]["success"])==(k=="both")for t in tasks)
        for seed,width in product(SEEDS,GROUPS):
            if (HERE/"verified-target.json").exists():
                return
            cases={cap:index[actor,seed,width,cap] for cap in STEPS}
            paths=[folder(phase,p) for p in cases.values()]
            assert paths[0].parent==paths[1].parent
            branch=paths[-1].parent
            tape=branch/"groups.jsonl"
            order=orders[str(seed)][actor]
            sampled,hits,spent=verify(cases,tape.read_bytes().splitlines(),bank,order,width)
            shown={t for t,k in order}
            final=root/f"{branch.name}.json"
            after=measure(paths[-1],cases[32]["weights"],rows,final)
            outputs.append(dict(actor=actor,seed=seed,group=width,weights=cases[32]["weights"],
                source=[digest(path/"summary.json") for path in paths],groups=digest(tape),tape=digest(final),
                dev=[p["dev"]for p in cases.values()],stage=[p["stage"]for p in cases.values()],counts=spent,
                sampled=sampled,outcomes={k:stats(tasks,shown,hits,before,after)for k,tasks in choices.items()}))
        print(actor,len(outputs),flush=True)
    total=sum(p["counts"]["commands"]for p in outputs)
    greedy=sum(s["n"] for p in outputs for s in p["outcomes"].values())
    course.register(root/"result.json",dict(registration=digest(root/"registration.json"),
        complete=digest(phase/"complete.json"), commands=total, greedy_rides=greedy, parents=greedy//6, samples=outputs))
    print("verified",len(outputs),total,greedy)


if __name__=="__main__":
    assert len(sys.argv) in (2,3) and sys.argv[2:] in ([],["--check"])
    main(int(sys.argv[1]),len(sys.argv)==3)
