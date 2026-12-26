"""Сопоставить 720 и 5686 доступных стартов без смены семейств и дистанций."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import pickle
import sys
from unittest.mock import patch

import torch

from early_family39 import LEADER,PARENT
from exposure39 import summarize
from frontier_data import FOLDER
import night
import own_grpo_transfer as online
from protocol import HERE, SEED, course, digest, read
from retry_course import RetrySchedule
from wide39_course import NativeOnly, AllStarts

OUT=HERE/"wide39"
SAMPLERS={"reference":RetrySchedule,"native":NativeOnly,"all":AllStarts}
PARENTS={39:("retention39-g1-direct",LEADER),38:("side-choice-prior-2048",PARENT)}
BUDGETS={39:(1024,4096,16384,65536),38:(4096,16384,65536)}


def register():
    source=read(HERE/"exposure39/result.json")
    assert source["selected_tasks"]==720 and source["bank_tasks"]==5686
    inputs={k:digest(HERE/k) for k in ("wide39_course.py","retry_course.py","night.py","pooled_groups.py",
              "own_grpo_transfer.py","greedy-retry/candidates.json","family-frontier/train.json","exposure39/result.json")}
    spec=dict(code=digest(Path(__file__)),files=inputs,parents={str(p):digest(d/"weights.pt") for p,(_,d) in PARENTS.items()},
        budgets={str(k):v for k,v in BUDGETS.items()},methods=list(SAMPLERS),seed=SEED,device="cuda",
        lr=.000025,temperature=.25,group=4,starts=16,design=(
        "Compare unchanged legacy G4x16 GRPO transfer from online39 and preparatory38 with two changes to "
        "the available pool. For every background draw advance exactly the same shadow 720-task sampler. "
        "Keep its family and band. Within that stratum draw without replacement from all released tasks "
        "using a separate RNG per family and band. The native arm replaces only original start draws "
        "(120 to 960, all 600 shorter starts unchanged); all widens all six bands. Same physical reward, "
        "Adam, freeze boundaries, eight-action public navigator, rotating old skills and own failed retries. "
        "Exact matching is by background slot; realized weak retries, commands per group, update counts and "
        "coverage can differ. The two expanded arms share a native stream within each seed. "
        "For each initialization keep both variants through 16384, then continue both to 65536. "
        "Compare to saved direct 39 and 38 controls at identical budgets. Repeat a best variant and "
        "matched source at seed+1 up to peak budget when >39 and above control, or gaining >=3 on at least "
        "two boundaries. Absolute release criterion remains 50 verified dev finishes by one frozen policy."))
    course.register(OUT/"registration.json",spec)
    return spec


def check():
    spec=register()
    frontier=read(FOLDER/"train.json")
    pools=read(HERE/"train-pools.json")
    pools.update(frontier)
    raw={x["task_id"]:x for v in frontier.values() for x in v}
    assert len(raw)==5686 and len({v["geometry"] for v in raw.values()})==960
    assert {v["geometry"] for v in raw.values()}.isdisjoint(
           v["geometry"] for group in read(FOLDER/"probe.json").values() for v in group)
    configs={p:read(HERE/"runs"/f"grpo-g4-{name}-s{SEED}-elite-transfer"/str(BUDGETS[p][0])/"summary.json")["config"]
             for p,(name,_) in PARENTS.items()}
    for p,cfg in configs.items():
        assert cfg["source_weights"]==spec["parents"][str(p)] and cfg["group"]==4 and cfg["starts_per_batch"]==16
        assert cfg["learning_rate"]==spec["lr"] and cfg["family_bank"]==digest(FOLDER/"train.json")
    runs={k:v(pools,SEED) for k,v in SAMPLERS.items()}
    for schedule in runs.values(): schedule.begin_block(configs[39])
    trace=defaultdict(list)
    for i in range(12960):
        triplet={k:v.next() for k,v in runs.items()}
        assert len({v[1] for v in triplet.values()})==1
        ref,nat,full=[v[0] for v in triplet.values()]
        if triplet["reference"][1]!="background":
            assert ref==nat==full
        else:
            bucket=runs["all"].stratum
            assert bucket[ref]==bucket[nat]==bucket[full]
            if bucket[ref][0]=="native": assert full==nat
            else: assert ref==nat
            for k,(tid,_) in triplet.items(): trace[k,bucket[tid]].append(tid)
        if i==103:
            for k,v in runs.items():
                sample=pickle.loads(pickle.dumps(v))
                assert pickle.dumps(sample.rng_select.getstate())==pickle.dumps(v.rng_select.getstate())
                assert sample.i==v.i
    counts=Counter()
    for (arm,k),values in trace.items():
        expected=12 if arm=="reference" or arm=="native" and k[0]!="native" else len(runs["all"].all_members[k])
        assert len(values)>=expected
        for start in range(0,len(values),expected):
            segment=values[start:start+expected]
            assert len(set(segment))==len(segment)
        counts[arm]+=len(set(values))
    assert counts==dict(reference=720,native=1560,all=5686)
    # Replay every real historical retry event and match the original schedule exactly.
    matched={}
    for p,(name,_) in PARENTS.items():
        sched=RetrySchedule(pools,SEED)
        sched.begin_block(configs[p])
        base=HERE/"runs"/f"grpo-g4-{name}-s{SEED}-elite-transfer"
        with (base/"groups.jsonl").open(encoding="utf-8") as f:
            n=0
            for line in f:
                rec=json.loads(line)
                assert sched.next()==(rec["task"],rec["kind"])
                if rec["wins"]<4: sched.weak.add(rec["task"])
                n+=1
        matched[str(p)]=n
    course.register(OUT/"check.json",dict(code=spec["code"],registration=digest(OUT/"registration.json"),
           historical_replay=matched,synthetic_schedule=12960,aligned_family_and_band=True,available_tasks=counts))
    print("Matched schedule",matched,dict(counts),flush=True)


def main():
    register()
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json") and torch.cuda.is_available()
    labels={x["task_id"]:(k,x["geometry"]) for k,v in read(FOLDER/"train.json").items() for x in v}
    results={}
    def one(p,arm,b,seed):
        name,folder=PARENTS[p]
        if arm!="reference": name=f"wide{p}-{arm}"
        original=night.run
        def fitted(cfg,*args):
            if arm!="reference":
                cfg=dict(cfg,pool_variant=arm,matched_schedule=digest(OUT/"registration.json"))
            return original(cfg,*args)
        with patch.object(online,"RetrySchedule",SAMPLERS[arm]),patch.object(night,"run",fitted):
            q=online.transfer(name,folder,[b],seed)[0]
        dest=HERE/"runs"/f"grpo-g4-{name}-s{seed}-elite-transfer"/str(b)
        s=read(dest/"summary.json")
        assert s["config"]["source_weights"]==digest(folder/"weights.pt")
        assert s["config"].get("pool_variant","reference")==arm
        detail=OUT/"coverage"/f"{p}-{arm}-{seed}-{b}.json"
        course.register(detail,summarize(dest,labels))
        results[p,arm,b,seed]=dict(parent=p,arm=arm,seed=seed,folder=dest.relative_to(HERE).as_posix(),
                                    coverage=digest(detail),**q)
        return (HERE/"verified-target.json").exists()
    for b in BUDGETS[39]:
        for p in PARENTS:
            if b in BUDGETS[p]:
                for arm in SAMPLERS:
                    if one(p,arm,b,SEED): return
    for p in PARENTS:
        options=[]
        for arm in ("native","all"):
            rows=[results[p,arm,b,SEED] for b in BUDGETS[p]]
            gains=[q["dev"]-results[p,"reference",q["budget"],SEED]["dev"] for q in rows]
            if any(q["dev"]>39 and diff>0 for q,diff in zip(rows,gains)) or sum(v>=3 for v in gains)>=2:
                options+=rows
        if options:
            best=max(options,key=lambda q:(q["dev"],q["stage"],-q["budget"]))
            for b in BUDGETS[p]:
                for arm in ("reference",best["arm"]):
                    if one(p,arm,b,SEED+1): return
                if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=list(results.values())))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    else: main()
