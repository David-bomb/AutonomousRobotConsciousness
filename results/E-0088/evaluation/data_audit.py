"""Verify split membership, held addresses, and physical labels from frozen raw files."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from oracle import distances

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = HERE.parent / "runs"
TRAIN = ROOT / "results/E-0020/train-t01/train.jsonl"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
SPLIT = ROOT / "results/E-0047/runs/J01/split.json"
WIT = ROOT / "results/E-0020/train-t01/custodian/routes.jsonl"
BASE = ROOT / "results/E-0021/conditional/runs/G05-u12.pt"
PINS = {TRAIN: "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV: "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        SPLIT: "3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
        WIT: "c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9",
        BASE: "a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"}
DELTAS = [(0,-1), (1,0), (0,1), (-1,0), (1,-1), (1,1), (-1,1), (-1,-1)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def by_name(path, names=None):
    out = {}
    with path.open("rb") as f:
        for line in f:
            if names is not None:
                token = re.search(rb'"name"\s*:\s*"([^"]+)"', line)
                if token is None:
                    raise ValueError(f"{path.name} has an unnamed row")
                if token.group(1).decode() not in names:
                    continue
            row = json.loads(line)
            name = row["name"]
            assert name not in out
            out[name] = row
    return out


def planned(train):
    selected = json.loads(SPLIT.read_bytes())
    families = defaultdict(list)
    for name in train:
        if selected[name] == "fit":
            families[train[name]["family"]].append(name)
    assert sum(map(len, families.values())) == 7200
    d, h = [], []
    remainder = {}
    for fam, names in sorted(families.items()):
        n, m = (48, 40) if fam == "rings" else (4, 5)
        order = sorted(names, key=lambda x: hashlib.sha256(("8801/" + x).encode()).hexdigest())
        d += order[:n]
        h += order[n:n+m]
        remainder[fam] = iter(order[n+m:])
    others = sorted(set(families)-{"rings"})
    rl = []
    for i in range(34):
        rl.extend(next(remainder["rings"]) for _ in range(6))
        for j in range(2):
            rl.append(next(remainder[others[(2*i+j) % len(others)]]))
    return {"D": d, "H": h, "rl": rl}


def check_panel(rr, plan):
    docs = by_name(RUNS / "RG01b/maps.jsonl")
    witness = by_name(WIT, set(plan["D"]))
    assert set(docs) == set(witness) == set(plan["D"])
    agg = defaultdict(lambda: {"views": 0, "eligible": 0, "I": Counter(), "J": Counter(),
                               "I_mass": [], "J_mass": []})
    for name, row in docs.items():
        truth = rr[name]
        grid = truth["grid"]
        width = len(grid[0])
        road = {(x, y) for y, line in enumerate(grid) for x, c in enumerate(line) if c != "#"}
        path = [tuple(p) for p in witness[name]["path"]]
        expected_tape = []
        for i in range(max(v["step"] for v in row["views"])):
            x, y = path[i]
            xn, yn = path[i+1]
            move = xn-x, yn-y
            assert {path[i+1], (xn, y), (x, yn)} <= road
            expected_tape.append(str(DELTAS.index(move)))
        assert "".join(expected_tape) == row["witness_commands"]
        for depth, item in zip((.15, .55), row["views"], strict=True):
            assert item["step"] == min(len(path)-2, int(depth*(len(path)-1)))
            x, y = path[item["step"]]
            assert item["pos"] == y*width+x
            tx, ty = item["target"] % width, item["target"] // width
            assert grid[ty][tx] in "BFR"
            back = distances(road, (tx, ty))
            right = []
            for i, (dx, dy) in enumerate(DELTAS):
                p = x+dx, y+dy
                if {p, (x+dx,y), (x,y+dy)} <= road and back[p]+1 == back[x,y]:
                    right.append(i)
            assert item["correct"] == right
            assert item["at_target"] == int((x,y) == (tx,ty))
            dist = distances(road, (x,y))
            sensors = [min((v for (u,z),v in dist.items() if grid[z][u]==c), default=None) for c in "FR"]
            assert sensors == item["readings"]
            for key in (truth["family"], "all", "target-family" if truth["family"]=="rings" else "others"):
                totals = agg[key]
                totals["views"] += 1
                totals["eligible"] += int(bool(right))
                for arm in "IJ":
                    rec = item[arm]
                    metric = sum(rec["proposal"][i] for i in right)
                    assert abs(metric-rec["mass"]) < 1e-6
                    for address in rec["lengths"]:
                        p = address["target"] % width, address["target"] // width
                        assert dist[p] == address["actual"]
                    totals[arm][rec["reason"]] += 1
                    totals[arm]["proposal_used"] += int(rec["n"] > 0)
                    totals[arm]["physical_change"] += int(rec["changed"])
                    if right:
                        totals[arm+"_mass"].append(metric)
    for group in agg.values():
        for arm in "IJ":
            vals = group.pop(arm+"_mass")
            group[arm+"_mean_mass"] = sum(vals)/len(vals) if vals else None
    return dict(agg)


def training_trace(tape, level):
    grid = level["grid"]
    road = {(x, y) for y, row in enumerate(grid) for x, val in enumerate(row) if val != "#"}
    start, = ((x,y) for x,y in road if grid[y][x] == "A")
    goal, = ((x,y) for x,y in road if grid[y][x] == "B")
    weight = distances(road, goal)
    fuel, health = level["fuel"], level["health"]
    x,y = start
    counts = [0, 0]
    status = "RUNNING"
    for step, code in enumerate(tape["moves"], 1):
        assert status == "RUNNING"
        dx, dy = DELTAS[int(code)]
        p = x+dx,y+dy
        fuel -= 1
        health -= int(step % 2 == 0)
        if {p,(x+dx,y),(x,y+dy)} <= road:
            x,y = p
            if grid[y][x] == "F":
                counts[0] += 1
                fuel = 100
            if grid[y][x] == "R":
                counts[1] += 1
                health = 100
        if (x,y) == goal:
            status = "SUCCESS"
        elif fuel == 0:
            status = "EMPTY"
        elif health == 0:
            status = "BROKEN"
        elif step == 8*len(grid)*len(grid[0]):
            status = "LIMIT"
    n = len(tape["moves"])
    ds, de = weight[start], weight[x,y]
    reward = (status == "SUCCESS") + .15*max(-1,min(1,(ds-de)/max(1,ds))) - .001*min(n,150)
    assert (tape["status"],tape["steps"],tape["refuels"],tape["repairs"]) == (status,n,*counts)
    assert (tape["start_length"],tape["end_length"]) == (ds,de)
    assert abs(tape["reward"]-reward) < 1e-10


def check_update(folder, rr):
    import numpy as np
    import torch
    from torch import nn
    torch.set_num_threads(1)
    training = by_name(folder/"episodes.jsonl")
    for name, tape in training.items():
        training_trace(tape,rr[name])
    log = [json.loads(s) for s in (folder/"updates.jsonl").read_bytes().splitlines()]
    checkpoints = sorted(folder.glob("update-*.pt"))
    assert len(log) == len(checkpoints) == len(training)//8
    assert all(sha(file)==entry["sha"] for file,entry in zip(checkpoints,log))
    summary = json.loads((folder/"result.json").read_bytes())
    assert sum(map(lambda a:a["steps"],log)) == sum(r["steps"] for r in training.values()) == summary["steps"]
    assert all(up["peak_reserved"] <= .32*2**30 and up["initial_ratio_error"] <= 1e-4 for up in log)
    def network(path):
        state = torch.load(path, map_location="cpu",weights_only=True)
        head = nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,1))
        head.load_state_dict({k.removeprefix("turn."):v for k,v in state.items()})
        return head
    first, after = network(folder/"initial.pt"), network(checkpoints[0])
    proof = np.load(folder/"proof.npz",allow_pickle=False)
    def probabilities(head,x,base):
        with torch.no_grad():
            shift = 2*head(torch.from_numpy(x)).squeeze(-1).tanh()
            return (torch.from_numpy(base)+shift).softmax(-1).numpy()
    before_p = probabilities(first,proof["x"],proof["base"])
    after_p = probabilities(after,proof["x"],proof["base"])
    assert np.allclose(before_p,proof["before"],rtol=0,atol=2e-6)
    assert np.allclose(after_p,proof["after"],rtol=0,atol=2e-6)
    delta = float(np.max(np.abs(before_p-after_p)))
    assert abs(delta-log[0]["physical"]) <= 2e-6
    batch = np.load(folder/"batch.npz",allow_pickle=False)
    probs = probabilities(first,batch["x"],batch["base"])[np.arange(len(batch["actions"])), batch["actions"]]
    assert np.allclose(probs,np.exp(batch["old"]),rtol=5e-5,atol=1e-7)
    values = list(training.values())[:8]
    adv = [r["reward"]-sum(x["reward"] for x in values)/8 for r in values]
    assert all(min(abs(a-float(v)) for a in adv) < 1e-8 for v in batch["adv"])
    assert sha(folder/"final.pt")==sha(checkpoints[-1])
    return {"N":len(training),"initial":sha(folder/"initial.pt"),"final":sha(folder/"final.pt"),
            "first_delta":delta,"largest_weight_update":max(up["weight_delta"] for up in log),
            "peak_reserved":max(up["peak_reserved"] for up in log),
            "peak_allocated":max(up["peak_allocated"] for up in log),
            "adam_steps":sum(up["adam"] for up in log),"witness_steps":summary["steps"],
            "paths_source":str(folder/"episodes.jsonl")}


def eval_arms(folder, names):
    labels = ["G05", "I-initial", "I-final", "J-initial", "J-final"]
    data = {}
    summary = {}
    for lab in labels:
        group = by_name(folder/(lab+".jsonl"))
        assert set(group)==set(names)
        data[lab]=group
        fam = defaultdict(lambda: Counter())
        wins = steps = successful_length = 0
        for rec in group.values():
            assert rec["steps"]==len(rec["moves"])==sum(rec["reasons"].values())
            assert bool(rec["success"])==(rec["status"]=="SUCCESS") and not rec["counts"].get("fallback_changed")
            wins+=rec["success"]
            steps+=rec["steps"]
            successful_length += rec["steps"]*rec["success"]
            group_stat=fam[rec["family"]]
            group_stat["maps"]+=1
            group_stat["wins"]+=rec["success"]
            group_stat["changed"]+=rec["counts"]["greedy_changed"]
            group_stat["multiple"]+=rec["counts"]["support_multiple"]
            group_stat["proposal_steps"]+=len(rec["belief"])
        summary[lab]={"families":dict(fam),"wins":wins,"steps":steps,"win_steps":successful_length}
    pairs = {}
    for left,right in [("J-final","I-final"),("J-final","J-initial"),("I-final","I-initial"),("J-initial","I-initial"),("J-final","G05")]:
        agg = defaultdict(Counter)
        for name,a in data[left].items():
            b=data[right][name]
            for f in (a["family"],"all"):
                agg[f][("gains" if a["success"]>b["success"] else "losses" if a["success"]<b["success"] else "ties")]+=1
                agg[f]["changed_tapes"]+=int(a["moves"]!=b["moves"])
        pairs[left+" vs "+right]=dict(agg)
    return {"arms":summary, "pairs":pairs}


def main():
    out = HERE/"V88-FIT-1"
    out.mkdir(exist_ok=True)
    pinset = {str(p):sha(p) for p in PINS}
    assert all(pinset[str(p)]==h for p,h in PINS.items())
    for sub in ("RG00","RG01","RG01b","RG02p-I","RG02p-J","RG02t-I","RG02t-J","RG03H","RG03D"):
        for path in (RUNS/sub).iterdir():
            if path.is_file():
                pinset[str(path)]=sha(path)
    for path in [RUNS/"budget.json",Path(__file__).resolve(),HERE/"oracle.py"]:
        pinset[str(path)]=sha(path)
    with (out/"pins.json").open("x", encoding="utf-8") as f:
        json.dump(pinset,f,indent=2)
    fit = {name for name,group in json.loads(SPLIT.read_bytes()).items() if group=="fit"}
    rr = by_name(TRAIN,fit)
    plan = planned(rr)
    assert plan == json.loads((RUNS/"RG00/split.json").read_bytes())
    assert len(set(plan["D"]+plan["H"]+plan["rl"])) == 441
    panel=check_panel(rr,plan)
    panel_raw=json.loads((RUNS/"RG01b/result.json").read_bytes())
    for fam,group in panel_raw.items():
        for arm in "IJ":
            assert abs(group[arm]["mass"]-panel[fam][arm+"_mean_mass"]) < 1e-6
    budget = json.loads((RUNS/"budget.json").read_bytes())
    n=budget["N"]
    training = {}
    for tag in ("RG02p-I","RG02p-J","RG02t-I","RG02t-J"):
        folder=RUNS/tag
        expected = plan["rl"][:16] if tag.startswith("RG02p") else plan["rl"][16:16+n]
        assert list(by_name(folder/"episodes.jsonl"))==expected
        training[tag]=check_update(folder,rr)
    assert len({x["initial"] for x in training.values()})==1
    duration=sum(json.loads((RUNS/f"RG02p-{a}/result.json").read_bytes())["seconds"] for a in "IJ")
    assert n==max([v for v in (64,128,256) if v*duration/16<=1000] or [16])
    development=by_name(DEV)
    compared={"H":eval_arms(RUNS/"RG03H",plan["H"]), "D":eval_arms(RUNS/"RG03D",development)}
    for panel_key in "HD":
        ref=json.loads((RUNS/("RG03"+panel_key)/"result.json").read_bytes())["candidates"]
        for arm,group in compared[panel_key]["arms"].items():
            assert (group["wins"],group["steps"],group["win_steps"])==tuple(ref[arm][k] for k in ("success","steps","win_steps"))
            assert {f:v["wins"] for f,v in group["families"].items()}==ref[arm]["families"]
    arms=compared["D"]["arms"]
    selected=max(("initial","final"), key=lambda p:(arms["J-"+p]["wins"],-arms["J-"+p]["win_steps"]))
    verdict=json.loads((RUNS/"RG03D/result.json").read_bytes())
    assert verdict["selected"]==selected and verdict["sha"]==sha(RUNS/f"RG02t-J/{selected}.pt")==sha(RUNS/"RG03D/selected.pt")
    assert all(sha(Path(path))==h for path,h in pinset.items())
    output={"split_counts":{k:len(v) for k,v in plan.items()},"N":n,"failed_panel":"RG01; duplicate key mass; 0 rows",
            "panel":panel,"training":training,"matched_held_and_dev":compared,"selected":selected,"weights_sha256":verdict["sha"]}
    with (out/"audit.json").open("x",encoding="utf-8") as f:
        json.dump(output,f,indent=2)
    print("plan, tapes, rewards, CPU recompute of recorded CUDA probabilities, comparison panels agree")


if __name__=="__main__":
    main()
