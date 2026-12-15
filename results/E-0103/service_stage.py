"""E-0103. Парное сравнение отдельного обучения обслуживанию, только после возобновления."""
from pathlib import Path
from unittest.mock import patch
import sys
import torch

import measure
import night
from family_report import publish
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, course, digest, read
from service_stage_data import OUT, SIZES, bank
from service_stage_metrics import skills, intermediate, training
from service_stage_schedule import Lessons

PREP = HERE/"service-positive-preparation"
DECISION = HERE/"greedy-retry/decisions/uniform-diagnostic.json"
DESIGN = read(OUT/"design.json")
TARGET = HERE/"verified-target.json"
RELEASE = OUT/"first-turn-v2"


def registration():
    files = ["service_stage"+s+".py" for s in ("","_data","_schedule","_metrics","_check")]
    files += ["night.py","objectives.py","measure.py","pooled_groups.py","retry_course.py","family_report.py",
              "service-stage/design.json","service-stage/data.json","service-stage/probes.json","train-pools.json",
              "service-bridge/train.json","family-frontier/train.json","greedy-retry/candidates.json",
              "greedy-retry/decisions/uniform-diagnostic.json","service-positive-preparation/training-registration.json"]
    donors = {}
    for name,folder in DESIGN["donors"].items():
        w = digest(HERE/folder/"weights.pt")
        assert read(HERE/folder/"summary.json")["weights"] == w
        donors[name] = w
    return dict(files={f:digest(HERE/f) for f in files}, donors=donors,
        device="cuda", temperature=.25, epochs=2, lr=DESIGN["lr"], fresh_adam=True,
        reward="log-linear-exp", stages=SIZES, max_additional_blocks=6,
        screen="Fixed comparison at 4096 and 16384 physical commands. First maximum at 16384 by passed service gates, minimum group, total service credits, retained skills 1-3, dev and fewer dev bumps. Keep ordinary control even if better.",
        transfer="Repeat the selected service arm and ordinary in each registered pair, including two future nominees. New Adam. Same seed and data within a pair. Always verify and stop on dev >=50.",
        lessons="Stage 4 then 5. Advance at >=17/20 and >=4/5 per group with stage 4 retained. After both pass return to ordinary. On failure expand arm alone adds the next nested prefix after within-block retries. After screen, diagnostic extensions of expand and staged from the same donor at equal cumulative budgets. Keep these out of screening. Stop at exhausted bank or when gates pass. No held-out task or command is supplied to the sampler.")


def resolve(tag):
    if tag=="scratch":
        return None
    if tag in DESIGN["donors"]:
        folder = HERE/DESIGN["donors"][tag]
        assert digest(folder/"weights.pt")==read(RELEASE/"registration.json")["donors"][tag]
    else:
        assert tag in ("safe","hard")
        complete = read(PREP/"complete.json")
        assert complete["registration"]==digest(PREP/"training-registration.json")
        n = read(PREP/"nominations.json")["nominees"][tag]
        assert n["arm"]==tag and n["step"] in read(PREP/"training-registration.json")["prep"]
        folder = PREP/tag/"models/warm"/str(n["step"])
    assert digest(folder/"weights.pt")==read(folder/"summary.json")["weights"]
    return folder


def config(spec, arm, budget, state, source):
    tag,method,g,seed = spec
    assert (method=="grpo" and g==4) or (method in ("grpo","gspo","sapo","llds") and g==32)
    assert arm in [DESIGN["baseline"],*DESIGN["variants"]]
    return dict(origin=f"svc-{tag}-{arm}", method=method, group=g, seed=seed, budget=budget,
        lesson=state[0], size=state[1], arm=arm, course="service-bridge", temperature=.25,
        starts_per_batch=WIDTH if g==4 else 1, learning_rate=DESIGN["lr"],
        selection_sha=digest(DECISION), selection_file=DECISION.name, source_weights=source,
        family_bank=digest(HERE/"family-frontier/train.json"), study=digest(RELEASE/"registration.json"))


def initial(arm):
    return ("mixed",0) if arm=="ordinary" else ("4",20)


def advance(arm,state,gates):
    skill,size = state
    if skill=="mixed":
        return state
    if skill=="5" and not gates["4"]:
        return ("4",20)
    if gates[skill]:
        return ("5",20) if skill=="4" else ("mixed",0)
    if arm=="expand" and size < SIZES[skill][-1]:
        return skill,SIZES[skill][SIZES[skill].index(size)+1]
    return state


def score(result):
    metrics = result["metrics"]
    quals = [x["qualified"] for x in metrics["groups"].values()]
    return (sum(metrics["gates"].values()),min(quals),sum(quals),sum(result["skills"][:3]),
            result["dev"],-result["bumps"])


def run_point(spec, arm, b, state, pool, rows):
    donor = resolve(spec[0])
    source = digest(donor/"weights.pt") if donor else "scratch"
    cfg = config(spec,arm,b,state,source)
    original = measure.initialize
    def initialize(name,seed):
        assert name==cfg["origin"] and seed==cfg["seed"]
        learner = original("scratch",seed)
        if donor:
            learner.net.load_state_dict(torch.load(donor/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state and next(learner.net.parameters()).is_cuda
        for group in learner.optim.param_groups:
            group["lr"] = cfg["learning_rate"]
        return learner

    trainer = fit_pooled if cfg["group"]==4 else night.fit
    with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",trainer):
        result = night.run(cfg,pool,rows,Lessons)
    folder = HERE/"runs"/night.key(cfg)/str(b)
    if donor:
        base = HERE/"baselines"/f"{cfg['origin']}-{cfg['seed']}"
        assert read(base/"dev/rides.json")==read(donor/"dev/rides.json")
    if result["dev"]>=DESIGN["goal"]:
        night.verify_candidate(cfg,result)
        publish()
        return None
    path = folder/"service-metrics.json"
    if not path.exists():
        metrics = skills(read(folder/"stage/rides.json"))
        course.register(path,dict(folder=folder.relative_to(HERE).as_posix(),config=cfg,
            metrics=metrics,probe=intermediate(folder), training=training(folder,rows,result["groups"]),
            **{k:result[k] for k in ("dev","skills","commands","updates","bumps","weights")}))
    record = read(path)
    assert record["weights"]==result["weights"]==digest(folder/"weights.pt") and record["config"]==cfg
    publish()
    return record


def compare(spec,arms,pool,rows,extra=False):
    log = {a:[] for a in arms}
    state = {a:initial(a) for a in arms}
    def block(b,selected):
        for a in selected:
            if TARGET.exists():
                return False
            point = run_point(spec,a,b,state[a],pool,rows)
            if point is None:
                return False
            log[a].append(point)
            state[a] = advance(a,state[a],point["metrics"]["gates"])
        return True
    for budget in DESIGN["budgets"]:
        if not block(budget,arms):
            return None
    if extra:
        # Keep longer comparisons separate from the common screening budget.
        for _ in range(read(RELEASE/"registration.json")["max_additional_blocks"]):
            last = log["expand"][-1]
            cfg = last["config"]
            skill = cfg["lesson"]
            if state["expand"][0]=="mixed" or (cfg["size"]==SIZES[skill][-1] and not last["metrics"]["gates"][skill]):
                break
            budget += 16384
            if not block(budget,["staged","expand"]):
                return None
    return log


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():
        return
    assert read(RELEASE/"registration.json")==registration()
    check = read(RELEASE/"check.json")
    assert check["registration"]==digest(RELEASE/"registration.json")
    admission = read(RELEASE/"admission.json")
    assert admission["original"]==digest(OUT/"admission.json")
    assert admission["check"]==digest(RELEASE/"check.json") and admission["registration"]==check["registration"]
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    pool = bank()
    rows = {x["task_id"]:x for group in pool.values() for x in group}
    arms = [DESIGN["baseline"],*DESIGN["variants"]]
    results = compare(DESIGN["screen"],arms,pool,rows,extra=True)
    if results is None:
        return
    end = len(DESIGN["budgets"])-1
    best = max(DESIGN["variants"], key=lambda a:score(results[a][end]))
    course.register(OUT/"screen.json",dict(arms=results,selected=best,
                    better_than_control=score(results[best][end])>score(results["ordinary"][end])))
    pairs = []
    for i,spec in enumerate(DESIGN["pairs"]):
        pair = compare(spec,["ordinary",best],pool,rows)
        if pair is None:
            return
        path = OUT/f"pair-{i+1:02d}.json"
        course.register(path,dict(spec=spec,comparison=pair))
        pairs.append(dict(path=path.name,sha=digest(path)))
    course.register(OUT/"complete.json",dict(registration=check["registration"],screen=digest(OUT/"screen.json"),
        selected=best,pairs=pairs))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        from service_stage_check import check
        check()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Expected --check or no arguments")
