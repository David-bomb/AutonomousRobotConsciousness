"""E-0103, фаза 62. Сравнение замороженных весов. Результаты не участвуют в отборе."""
from collections import Counter
from pathlib import Path
import torch

from protocol import HERE, SEED, course, digest, read
from policy_impl import Navigator
from retry_candidates import rides

BANK = HERE / "service-goal-holdout"
PREP = HERE / "service-positive-preparation"
OUT = PREP / "paired-audit"
BUDGETS = (12288, 16384, 24576, 32768)


def candidates():
    yield "start", 8192, HERE/"elite-initialization/models/warm/8192"
    for b in BUDGETS:
        yield "original", b, HERE/"achieved-elite/achieved-more/models/warm"/str(b)
    for b in BUDGETS:
        for arm in ("safe","hard"):
            folder = PREP/arm/"models/warm"/str(b)
            if (folder/"service-goal-probe.json").exists():
                yield arm, b, folder


def banks():
    result = {}
    for split, n, parents in (("train",140,78),("probe",17,17)):
        data = read(BANK/(split+".json"))
        assert set(data)=={"safe","hard"}
        for k,rows in data.items():
            assert len(rows)==len({x["task_id"] for x in rows})==n
            assert len({x["parent"] for x in rows})==parents
            assert all((x["feasible_length"]>x["shortest"])==(k=="hard") for x in rows)
        assert all(x["parent"]==y["parent"] for x,y in zip(*data.values(),strict=True))
        result[split]=data
    assert {x["parent"] for x in result["train"]["hard"]}.isdisjoint(x["parent"] for x in result["probe"]["hard"])
    return result


def summarize(rows, records, reference):
    assert len(records)==len(rows)
    counts=Counter()
    gains,lost=[],[]
    for x,t in zip(rows,records,strict=True):
        assert x["name"]==t["name"] and t["steps"]==len(t["commands"])
        assert t["success"]==(t["status"]=="SUCCESS") and t["shortest"]==x["feasible_length"]
        assert bool(t["actual_return"])==bool(t["success"])
        assert not t["success"] or t["services"]
        counts.update(wins=t["success"],service=int(bool(t["services"])),commands=t["steps"],
                      reward=t["actual_return"],bumps=t["bumps"],n=1)
        if reference is not None:
            delta=t["success"]-reference[t["name"]]
            if delta: (gains if delta==1 else lost).append(t["name"])
    return dict(counts,avg_return=counts["reward"]/counts["n"],gained=gains,lost=lost)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data=banks()
    OUT.mkdir(exist_ok=True)
    spec=dict(device="CPU",greedy=True,selection=False,code=digest(Path(__file__)),
              rides=digest(HERE/"retry_candidates.py"),prep=digest(PREP/"training-registration.json"),
              seed=SEED,budgets=BUDGETS,banks={s:digest(BANK/(s+".json")) for s in data})
    frozen=read(BANK/"training-registration.json")
    assert spec["banks"]=={"train":frozen["train"],"probe":frozen["held"]}
    assert frozen["pairs"]==read(PREP/"data-registration.json")["bank"]==digest(BANK/"pairs.json")
    course.register(OUT/"registration.json",spec)
    controls={}
    for arm,b,folder in candidates():
        summary=read(folder/"summary.json")
        assert digest(folder/"weights.pt")==summary["weights"]
        dest=OUT/f"{arm}-{b}"
        dest.mkdir(exist_ok=True)
        record=dict(weights=summary["weights"],arm=arm,step=b,source=folder.relative_to(HERE).as_posix(),
                    dev=summary["dev"],skills=summary["skills"],registration=digest(OUT/"registration.json"))
        net=None
        for split,bank in data.items():
            for kind,rows in bank.items():
                key=f"{split}-{kind}"
                path=dest/(key+".json")
                if split=="probe" and arm in ("safe","hard"):
                    check=read(folder/"service-goal-probe.json")
                    assert check["weights"]==summary["weights"] and check["bank"]==spec["banks"][split]
                    path=folder/("held-service-"+kind+".json")
                    assert path.exists()
                if not path.exists():
                    if net is None:
                        net=Navigator().eval()
                        net.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"])
                    tape=[]
                    for i in range(0,len(rows),20):
                        tape.extend(rides(net,rows[i:i+20],0.,SEED))
                    course.register(path,tape)
                records=read(path)
                reference=controls.get((b,key))
                if arm in ("safe","hard"): assert reference is not None
                if arm=="original": controls[b,key]={t["name"]:t["success"] for t in records}
                metrics=summarize(rows,records,reference)
                if split=="probe" and arm in ("safe","hard"):
                    assert check["scores"][kind]==metrics["wins"]
                record[key]=dict(metrics,tape=path.relative_to(HERE).as_posix(),sha=digest(path))
        course.register(dest/"metrics.json",record)
        print(arm,b,[record[k]["wins"] for k in ("train-safe","train-hard","probe-safe","probe-hard")],flush=True)


if __name__=="__main__":
    main()
