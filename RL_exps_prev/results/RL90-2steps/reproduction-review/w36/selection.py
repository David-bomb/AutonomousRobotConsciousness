"""Rerun the nine nearest configurations, two holds, and W36 promotion trips."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from prepare import DIPLOM, LAB, OUT, ORIGINAL, RUN, WIT, sha, write
from w36_runtime import BRANCH, BRANCH_OUT, RL, ROOT, workers

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path[:0] = [str(RL / "witness/specific-stations"), str(ORIGINAL)]
import station_trials as trials
import station_policy as pol
from maze.environment import Environment, Status
import torch

FRESH = BRANCH_OUT / "selection-trips"
TRAIN = (BRANCH_OUT if BRANCH=="rebuilt-parent" else OUT) / "trained"


def start(phase):
    global configs, net
    torch.set_num_threads(1)
    assert pol.DIP.resolve()==ROOT.resolve()
    assert pol.BASE.resolve()==(RL/"wave9").resolve()
    assert pol.margin.previous.HERE.resolve()==(RL/"transfer/first-choice").resolve()
    if phase == "pick":
        net = pol.Stations()
        net.load_state_dict(torch.load(TRAIN / "nearest-head.pt", weights_only=True)["state"])
        net.requires_grad_(False).eval()
        configs = {name:cfg for name,cfg in trials.CONFIG.items() if cfg[0] == "nearest"}
    else:
        controller = pol.load((BRANCH_OUT / "nearest-frozen.pt").read_bytes())
        net = controller.net
        configs = {"nearest":controller.cfg}


def drive(job):
    label, row = job
    dest = FRESH / label / (row["name"] + ".json")
    if dest.exists():
        return
    level = trials.level(row)
    base_label = "first" if label in ("dev", "1", "2", "3", "4") else "wave9"
    # Runs have common histories until the first disagreeing action. Clone the
    # environment and its mutable public memory at each divergence, as in compare_probe.
    stack = [(Environment(level, health_period=2), (None,None), bytearray(), [base_label,*configs], 0)]
    runs = {}
    while stack:
        env, pair, actions, modes, edited = stack.pop()
        while env.status is Status.RUNNING:
            v = env.view
            baseline = int(pol.reference(v,pair).argmax())
            by_action = {}
            active = any(mode != base_label for mode in modes) and pol.margin.previous.active(v)
            output = pol.predict(net,v,pair) if active else None
            for name in modes:
                action = baseline
                if active and name != base_label:
                    action = int(pol.adjust(v,pair,output,configs[name]).argmax())
                by_action.setdefault(action,[]).append(name)
            pair = (v.fuel_distance, v.repair_distance)
            primary, *other = by_action.items()
            for a,group in other:
                branch = copy(env)
                branch._memory = copy(env._memory)
                branch.step(pol.MOVES[a])
                stack.append((branch,pair,actions+bytes([a]),group,edited+int(a!=baseline)))
            a,modes = primary
            env.step(pol.MOVES[a])
            actions.append(a)
            edited += int(a!=baseline)
        for mode in modes:
            runs[mode] = dict(outcome=env.status.name, steps=env.steps, actions=actions.hex(),
                              refuels=env.refuels, repairs=env.repairs, changed=edited)
    write(dest,dict(id=row["name"],geometry=row["geometry"],runs=runs))
    for f in (pol.features,pol.reference,pol.margin.observation,pol.margin.previous.inputs,pol.margin.previous.baseline):
        f.cache_clear()


def rows(label):
    if label in ("pick","hold-1","hold-2"):
        p = WIT / (label + "-maps.jsonl")
        expected = json.loads((WIT/"bank-registration.json").read_bytes())["splits"][label]["maps_sha256"]
    elif label == "dev":
        p = DIPLOM / "results/E-0016/data/dev.jsonl"
        expected = "4ce3fcd9106332497bf6a6e6ad26040aae303fc297a77dc7606828c5edabe8a6"
    else:
        p = RUN / "transfer-banks-36" / ("block-" + label + ".jsonl")
        expected = json.loads((p.parent/"manifest.json").read_bytes())["banks"][p.name]["sha256"]
    assert sha(p) == expected, p
    batch = list(map(json.loads,p.read_bytes().splitlines()))
    assert len(batch) == len({r["geometry"] for r in batch}) == 100
    return batch


def freeze():
    ranking = {}
    configs = {k:c for k,c in trials.CONFIG.items() if c[0]=="nearest"}
    for key in configs:
        tags = Counter()
        for r in rows("pick"):
            arms = json.loads((FRESH/"pick"/(r["name"]+".json")).read_bytes())["runs"]
            tags[trials.paired(arms["wave9"],arms[key])] += 1
            tags["changes"] += arms[key]["changed"]
        ranking[key] = dict(wins=tags["both_success"]+tags["gain"],gained=tags["gain"],
                            lost=tags["loss"],changes=tags["changes"])
    winner = max(configs,key=lambda k:(ranking[k]["wins"],-ranking[k]["lost"],-ranking[k]["changes"]))
    pack = dict(state=torch.load(TRAIN/"nearest-head.pt",weights_only=True,map_location="cpu")["state"],
                config=configs[winner])
    dest = BRANCH_OUT/"nearest-frozen.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.save(pack,dest)
    write(BRANCH_OUT/"pick-decision.json",dict(winner=winner,ranking=ranking,config=configs[winner],sha256=sha(dest)))
    if BRANCH=="rebuilt-parent":
        previous=json.loads((LAB/"nearest-replication-plan.json").read_bytes())["configuration"]
        lock=dict(previous=previous,selected=configs[winner],same=previous==configs[winner],
                  head=sha(TRAIN/"nearest-head.pt"),parent=sha(RL/"wave9/seal.json"),selected_sha256=sha(dest))
        if previous!=configs[winner]:
            fixed=BRANCH_OUT/"original-config"
            fixed.mkdir(exist_ok=True)
            payload=fixed/"nearest-frozen.pt"
            if payload.exists():raise FileExistsError(payload)
            torch.save(dict(state=pack["state"],config=previous),payload)
            lock["fixed_sha256"]=sha(payload)
        write(BRANCH_OUT/"previous-config-lock.json",lock)
    print(winner,sha(dest),flush=True)


def promote():
    stats = {}
    for label in ("hold-1","hold-2","dev","1","2","3","4"):
        base = "wave9" if label.startswith("hold") else "first"
        pairs = []
        for r in rows(label):
            arm = json.loads((FRESH/label/(r["name"]+".json")).read_bytes())["runs"]
            pairs.append((arm[base]["outcome"]=="SUCCESS",arm["nearest"]["outcome"]=="SUCCESS"))
        stats[label] = dict(first=sum(a for a,b in pairs),candidate=sum(b for a,b in pairs),
                            rescued=sum(b and not a for a,b in pairs),lost=sum(a and not b for a,b in pairs))
    delta = [stats[k]["candidate"]-stats[k]["first"] for k in ("1","2","3","4")]
    previous = {r["geometry"]:r["actions"] for r in map(json.loads,
            (RUN/"first-central/first/dev.jsonl").read_bytes().splitlines())}
    assert len(previous)==100
    actual={r["geometry"]:json.loads((FRESH/"dev"/(r["name"]+".json")).read_bytes())["runs"]["first"]["actions"]
            for r in rows("dev")}
    old_exact=sum(tape==previous[k] for k,tape in actual.items())
    runtime=json.loads((BRANCH_OUT/"runtime-inputs.json").read_bytes())
    parent_episodes=(Path(runtime["parent"]).parent/"new-control/episodes.json" if BRANCH=="rebuilt-parent"
                     else RUN/"wave9-control/episodes.json")
    independent={r["geometry"]:r for r in json.loads(parent_episodes.read_bytes()) if r["split"]=="dev"}
    assert set(independent)==set(actual) and all(r["seal_sha256"]==runtime["seal"] for r in independent.values())
    exact=sum(sha256(bytes.fromhex(tape)).hexdigest()==independent[k]["actions_sha256"] for k,tape in actual.items())
    scores_pass=sum(delta)>=4 and min(delta)>=-4 and stats["dev"]["candidate"]>=87
    write(BRANCH_OUT/"baseline-dev-comparison.json",dict(registered_parent_matches=exact,archived_parent_matches=old_exact,
          registered_parent_seal=runtime["seal"],registered_episodes_sha256=sha(parent_episodes)))
    write(BRANCH_OUT/"promotion.json",dict(scores=stats,baseline_dev_exact=exact,score_thresholds_pass=scores_pass,promoted=(scores_pass and exact==100)))
    print(stats,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=["pick","freeze","trials","promote"])
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if args.phase=="freeze":
        return freeze()
    if args.phase=="promote":
        return promote()
    labels=["pick"] if args.phase=="pick" else ["hold-1","hold-2","dev","1","2","3","4"]
    jobs=[]
    for label in labels:
        (FRESH/label).mkdir(exist_ok=True,parents=True)
        jobs.extend((label,r) for r in rows(label))
    with ProcessPoolExecutor(workers(args.workers),initializer=start,initargs=(args.phase,)) as pool:
        for i,_ in enumerate(pool.map(drive,jobs),1):
            if i%25==0: print(i,len(jobs),flush=True)


if __name__ == "__main__":
    main()
