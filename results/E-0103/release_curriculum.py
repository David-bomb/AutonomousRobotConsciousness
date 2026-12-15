"""Учить сети передавать управление всё раньше относительно первого действия, которое спасает поездку."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import pickle
import random
import sys
from unittest.mock import patch

import torch
from achieved_prefix_release import OUT as FORKS
from archive_achieved_peak import PARENT
from family_report import publish
from frontier import probes
from frontier_data import FOLDER
import measure
import native_suffix_course as suffix
import night
from protocol import HERE, SEED, Schedule, course, digest, read

OUT = HERE / "release-curriculum"
WARM = "native-release34"
ARMS = ("native","after","before","fade")
BUDGETS = (16384,65536,131072)


def prepare():
    measured = read(FORKS/"result.json")
    assert measured["eligible"]
    tasks = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    cases = {}
    strata = defaultdict(list)
    for tid,sha in sorted(measured["files"].items()):
        file = FORKS/"cases"/(tid+".json")
        assert digest(file)==sha
        d = read(file)
        if d["native_records"]["0"]["success"]:
            continue
        f = next((f for f in d["flips"] if f["helpful"]),None)
        if f is None:
            continue
        k = f["k"]
        win = d["native_records"][str(k)]
        loss = d["native_records"][str(f["prior"])]
        correct = [j for j in d["changes"] if j<=k]
        assert win["success"] and not loss["success"] and win["commands"][:k-1]==loss["commands"][:k-1]
        assert win["commands"][k-1]!=loss["commands"][k-1] and correct[-1]==k and k<win["steps"]
        levels = sorted({0,k,*(j-1 for j in correct)},reverse=True)
        cases[tid] = dict(prefix=win["commands"][:k], levels=levels, helpful_action=int(win["commands"][k-1]),
                          original_action=int(loss["commands"][k-1]), family=tasks[tid]["family"], data=sha)
        strata[tasks[tid]["family"]].append(tid)
    assert len(cases)==measured["counts"]["rescued"]
    held = sorted(t for f,ts in sorted(strata.items()) for t in random.Random("E103-native-release/"+f).sample(
        sorted(ts), min(len(ts)-1,round(len(ts)/5))))
    course.register(OUT/"tasks.json",dict(source=digest(FORKS/"result.json"),held=held,cases=cases))


def register():
    prepare()
    spec = dict(driver=digest(Path(__file__)), tasks=digest(OUT/"tasks.json"),
                bank=digest(FOLDER/"train.json"), donor=digest(PARENT/"weights.pt"), archive=digest(FORKS/"result.json"),
                common={n:digest(HERE/n) for n in ("native_suffix_course.py","pooled_groups.py","objectives.py","night.py")},
                device="cuda", G=4, starts=16, seed=SEED, arms=ARMS, budgets=BUDGETS, lr=.000025, temperature=.25,
                design="On the first witnessed prefix whose release actually rescued a failed native map, k-1 still fails "
                "and k finishes. Reserve one fifth of rescue parents per family from all updates in this study. "
                "Six groups in ten target training rescue parents; the other four are native draws, including a retry of "
                "a training failure. Compare original A, fixed release after k, fixed release just before k and progressively "
                "earlier release. Fade begins before k; after >=3/4 finishes advance one level toward A, after 0/4 fall back "
                "one level toward k. Levels are the positions before consecutive genuinely non-greedy actions. "
                "Original stocks, full memory, unchanged target B, and original reward/horizon in all arms. "
                "Only newly sampled steps enter GRPO. Count all warmup commands and measure every model from native A. "
                "Pair four warm arms at 16384/65536 new commands. Continue best intervention and native control to 131072. "
                "Repeat best intervention and native control from scratch to 65536. If a warm point beats 34, repeat "
                "winner plus control at new seed through peak budget. Diagnostics include full greedy native40 and "
                "counts on the reserved rescue parents from A and the two critical releases. Native greedy dev50 stops.")
    course.register(OUT/"registration.json",spec)
    return spec


class ReleaseSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        tasks = read(OUT/"tasks.json")
        self.cases = tasks["cases"]
        held = set(tasks["held"])
        self.strata = {key:defaultdict(list) for key in ("target","native")}
        for r in pools["native"]:
            tid = r["task_id"]
            if tid not in held:
                self.strata["native"][r["family"]].append(tid)
                if tid in self.cases:
                    self.strata["target"][r["family"]].append(tid)
        self.decks, self.members, self.level = {}, {}, {}
        self.order = random.Random(f"E103-early-release/{seed}")
        self.last = None

    def begin_block(self,cfg):
        self.arm = cfg["course"].removeprefix("early-release-")
        assert self.arm in ARMS

    def draw(self,kind):
        family = self.strata[kind]
        if not self.decks.get(kind):
            self.decks[kind] = self.order.sample(sorted(family),len(family))
        f = self.decks[kind].pop()
        key = kind,f
        if not self.members.get(key):
            self.members[key] = self.order.sample(sorted(family[f]),len(family[f]))
        return self.members[key].pop()

    def next(self):
        slot = self.i%10
        self.i += 1
        self.last = None
        k = 0
        if slot<6:
            tid = self.draw("target")
            levels = self.cases[tid]["levels"]
            if self.arm=="after": k=levels[0]
            if self.arm=="before": k=levels[1]
            if self.arm=="fade": k=levels[self.level.get(tid,1)]
            self.last = tid
            kind = "release-"+str(k)
        elif slot==9 and self.weak:
            tid = self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(tid)
            kind = "retry"
        else:
            tid,kind = self.draw("native"),"native"
        suffix.selected.set((tid,k))
        return tid,kind

    def observe_group(self,kind,wins,count):
        if self.arm=="fade" and self.last is not None:
            tid = self.last
            self.level[tid] = max(0,min(len(self.cases[tid]["levels"])-1,
                self.level.get(tid,1)+int(wins>=3)-int(wins==0)))


def check():
    from achieved_prefix_native import trial
    from policy_impl import Navigator
    torch.set_num_threads(1)
    spec = register()
    pool = read(FOLDER/"train.json")
    tasks = read(OUT/"tasks.json")
    held = set(tasks["held"])
    schedules = [ReleaseSchedule(pool,SEED) for _ in ARMS]
    for a,s in zip(ARMS,schedules,strict=True):
        s.begin_block({"course":"early-release-"+a})
    restored = None
    counts = Counter()
    for i in range(1500):
        if i==700: restored=pickle.loads(pickle.dumps(schedules))
        draws = [s.next() for s in schedules]
        assert len({t for t,_ in draws})==1 and draws[0][0] not in held
        if restored is not None: assert [s.next() for s in restored]==draws
        wins=(i//7+i//33)%5
        if i%10<6:
            t = draws[0][0]
            ks = [int(k.removeprefix("release-")) for _,k in draws]
            levels=tasks["cases"][t]["levels"]
            assert ks[:3]==[0,levels[0],levels[1]] and ks[3] in levels
            counts.update(targeted=1,fade_from_A=ks[3]==0,fade_after_k=ks[3]==levels[0])
        for group in (schedules,restored or []):
            for s,(t,k) in zip(group,draws):
                s.observe_group(k,wins,4)
                if wins!=4: s.weak.add(t)
    assert counts["targeted"]==900 and counts["fade_from_A"] and counts["fade_after_k"]
    authored=read(suffix.OUT/"training-check.json")
    assert authored["driver"]==spec["common"]["native_suffix_course.py"] and authored["observations_match"]
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    rows={r["task_id"]:r for r in pool["native"]}
    source_scores=Counter()
    for tid in sorted(held):
        prefix=tasks["cases"][tid]["prefix"]
        z=trial(net,rows[tid],{"native":"","before":prefix[:-1],"after":prefix})
        source_scores.update({k:v["record"]["success"] for k,v in z.items()})
    assert source_scores["native"]==source_scores["before"]==0 and source_scores["after"]==len(held)
    course.register(OUT/"check.json",dict(driver=spec["driver"],held=len(held),fit=len(tasks["cases"])-len(held),
                    draws=1500,resumed=800,counts=counts,source_scores=source_scores,
                    suffix_check=digest(suffix.OUT/"training-check.json")))
    print("Release schedule",len(tasks["cases"])-len(held),len(held),counts,flush=True)


@torch.inference_mode()
def probe(folder,cases,held,rows):
    from achieved_prefix_native import trial
    from policy_impl import Navigator
    weight=folder/"weights.pt"
    path=folder/"held-release.json"
    if not path.exists():
        net=Navigator().eval()
        net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
        tapes={}
        counts=Counter()
        for t in held:
            p=cases[t]["prefix"]
            result=trial(net,rows[t],{"native":"","before":p[:-1],"after":p})
            tapes[t]=result
            counts.update({k:v["record"]["success"] for k,v in result.items()})
        course.register(path,dict(weights=digest(weight),n=len(held),counts=counts,tapes=tapes))
    r=read(path)
    assert r["weights"]==digest(weight) and r["n"]==len(held)
    return r["counts"]


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["driver"]==read(OUT/"check.json")["driver"]
    torch.set_num_threads(1)
    pool=read(FOLDER/"train.json")
    rows={r["task_id"]:r for r in pool["native"]}
    tasks=read(OUT/"tasks.json")
    held=set(tasks["held"])
    cases=tasks["cases"]
    old_init=measure.initialize
    def initialize(origin,seed):
        assert origin in (WARM,"scratch")
        learner=old_init("scratch" if origin=="scratch" else "grpo",seed)
        if origin==WARM: learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=spec["lr"]
        return learner
    def collect(learner,row,group):
        tid,k=suffix.selected.get()
        assert tid==row["task_id"] and tid not in held
        prefix=cases[tid]["prefix"][:k] if k else ""
        return suffix.collect(learner,row,group,prefix)
    points=[]
    def point(a,origin,seed,b):
        cfg=dict(method="grpo",group=4,origin=origin,course="early-release-"+a,seed=seed,budget=b,starts_per_batch=16,
                 learning_rate=spec["lr"],family_bank=spec["bank"],source_weights="scratch" if origin=="scratch" else spec["donor"],
                 release_data=spec["tasks"])
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"collect",collect),patch.object(night,"fit",suffix.fit):
            r=night.run(cfg,pool,rows,ReleaseSchedule)
        if r["dev"]>=50:
            night.verify_candidate(cfg,r)
            publish()
            return True
        folder=HERE/"runs"/night.key(cfg)/str(b)
        costs=Counter()
        with (folder.parent/"groups.jsonl").open(encoding="utf-8") as file:
            for line in file:
                g=json.loads(line)
                k=int(g["kind"].split("-")[1]) if g["kind"].startswith("release-") else 0
                p=cases[g["task"]]["prefix"][:k] if k else ""
                assert g["task"] not in held and all(z["commands"].startswith(p) and len(z["commands"])>k for z in g["rides"])
                costs.update(physical=sum(z["steps"] for z in g["rides"]),replayed=k*len(g["rides"]),groups=1)
                if g["group"]==r["groups"]: break
        assert costs["physical"]==r["commands"] and costs["groups"]==r["groups"]
        costs["sampled"]=costs["physical"]-costs["replayed"]
        course.register(folder/"release-costs.json",costs)
        h=probe(folder,cases,sorted(held),rows)
        native=probes(folder,folder/"weights.pt",read(FOLDER/"probe.json"))
        points.append(dict(arm=a,origin=origin,seed=seed,budget=b,dev=r["dev"],stage=r["stage"],held=native["native"]["wins"],
                      reserved=h,weights=r["weights"],**costs))
        publish()
        return False
    rank=lambda r:(r["dev"],r["held"],r["stage"],-r["budget"])
    for b in BUDGETS[:2]:
        for a in ARMS:
            if point(a,WARM,SEED,b): return
    chosen=max((r for r in points if r["arm"]!="native" and r["budget"]==BUDGETS[1]),key=rank)["arm"]
    for a in (chosen,"native"):
        if point(a,WARM,SEED,BUDGETS[2]): return
    best=max(points,key=rank)
    for b in BUDGETS[:2]:
        for a in (chosen,"native"):
            if point(a,"scratch",SEED,b): return
    if best["dev"]>34:
        for b in BUDGETS:
            for a in (best["arm"],"native" if best["arm"]!="native" else chosen):
                if point(a,WARM,SEED+1,b): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),points=points))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    else:
        from release_curriculum import main as execute
        execute()
