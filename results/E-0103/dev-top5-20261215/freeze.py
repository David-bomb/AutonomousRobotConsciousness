"""Фиксация пяти разных решений по исходным записям dev. Итоговый набор здесь не открывается."""
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_EVEN
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys

OUT = Path(__file__).resolve().parent
EXP = OUT.parent
ROOT = EXP.parents[1]
DEV = ROOT / "results/E-0018/data/dev.jsonl"
BANK_NAME = "maze/datasets/diverse-100.jsonl"
PROTOCOL = {
    "scope": "E-0103/runs/<branch>/<budget>, completed frozen post-RL snapshots. No preparations or voting.",
    "source": "Existing E-0018 dev tapes only, all 100 names; independent CPU replay for the top stratum.",
    "order": ["dev finishes descending", "sum of actual_return descending, Decimal rounded to 12 places, half-even",
              "total bumps ascending", "total steps ascending", "relative path ascending (ASCII)"],
    "deduplication": "Traverse this order. Retain the first per unique weights SHA-256 AND unique vector of commands ordered by dev name.",
    "target_path": BANK_NAME,
    "evaluation": "Only after direct user permission. Exactly 100 maps in file order per locked network. Greedy argmax, first index wins ties. No retries, updates, action mask, augmentation, ensemble, hints or checkpoint selection from new outcomes.",
    "model": "Navigator CNN in eval and inference_mode. Load frozen weights on CPU, float32, one thread, one policy call per command, seed 95002.",
    "observation": "BlindView via observe, no fuel or health. Window 3x3, masked memory 64x64, position and offset, F/R distances and availability, previous move and moved flag.",
    "actions": ["NORTH","EAST","SOUTH","WEST","NE","SE","SW","NW"],
    "physics": "maze.environment.Environment with its default 8*w*h limit, health_period=2, physical starting stores from the record. A collision counts as a step. Stop on first native terminal status.",
    "metrics": "SUCCESS/100 per model, EMPTY, BROKEN, LIMIT. Steps, collisions, repeats, service use and detours measured from tapes only. Dev and diverse v2 are separate banks, no name matching across banks.",
    "prohibited": "No access to validation-100, E-0020, historical test outputs or other closed data. No post-test selection or training.",
}
FILES = ["maze/" + f + ".py" for f in ("environment","grid","interface","levels","memory")] + [
    "results/E-0018/policy.py", "results/E-0094/policy_impl.py", "results/E-0101/route_length.py"]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def obj(path):
    return json.loads(path.read_bytes())


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def save_once(file, data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if file.exists():
        require(file.read_bytes() == raw, f"Immutable evidence changed: {file.name}")
        return
    with file.open("xb") as stream:
        stream.write(raw)


def dev_index():
    rows = [json.loads(v) for v in DEV.read_bytes().splitlines() if v]
    ids = {x["name"] for x in rows}
    require(len(rows) == len(ids) == 100, "dev identities")
    return ids


def freeze():
    src = obj(EXP/"data-check.json")["sources"]
    hashes = {k:sha(ROOT/k) for k in FILES}
    require(all(v==src[k] for k,v in hashes.items()), "Environment or interface changed")
    bank = sha(DEV)
    require(bank==src[DEV.relative_to(ROOT).as_posix()], "dev bank changed")
    ids = dev_index()
    files = sorted((EXP/"runs").glob("*/*/summary.json"))
    all_scores = {}
    relevant = []
    top = {}
    for value in (49,50):
        book = EXP/f"service-followup/dev-{value}-through-221.json"
        data = obj(book)
        require(data["source"] == sha(EXP/"service-followup/audit/through-221.json"), "dev audit")
        for record in data["samples"]:
            require(record["score"]==value and record["point"] not in top, "duplicate registration")
            top[record["point"]] = record
    for f in files:
        point = f.parent.relative_to(EXP).as_posix()
        require(re.fullmatch(r"runs/[a-zA-Z0-9._-]+/[0-9]+", point) and not re.search("test|validat|e-0020", point, re.I), point)
        info = obj(f)
        score = info["dev"]
        require(type(score) is int and 0<=score<=100, point)
        all_scores[point] = score
        if score>=49:
            relevant.append((point,info))
    require(len(files)==len(all_scores) and len(top)>=5 and {k for k,_ in relevant}==set(top), "Top stratum is not complete")
    ranking = []
    for point,info in relevant:
        folder = EXP/point
        sample = top[point]
        plan = obj(folder/"dev/plan.json")
        replay = obj(folder/"dev-native-cpu-replay.json")
        path = folder/"dev/rides.json"
        rows = json.loads(path.read_bytes(), parse_float=Decimal)
        weights = sha(folder/"weights.pt")
        require(weights==sample["weights"]==info["weights"]==plan["weights"]==replay["weights"], point)
        require(sample["tape"]==sha(path)==replay["tape"], point)
        require(replay["bank"]==bank and replay["all_records_equal"] and replay["n"]==100, point)
        require(len(plan["ids"])==len(rows)==100 and {z["name"] for z in rows}==ids==set(plan["ids"]) and plan["greedy"], point)
        require(all(z["success"]==(z["status"]=="SUCCESS") and z["steps"]==len(z["commands"]) and
                    z["reward"]=="log-linear-exp" and 0<=z["actual_return"]<=1 for z in rows), point)
        total = sum(z["steps"] for z in rows)
        score = sum(z["success"] for z in rows)
        require(score==info["dev"]==replay["dev"]==sample["score"] and total==sample["commands"]==replay["commands"],point)
        ret = sum(Decimal(z["actual_return"]) for z in rows).quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_EVEN)
        commands = sorted([z["name"],z["commands"]] for z in rows)
        ranking.append(dict(point=point,phase=sample["phase"],wins=score,return_sum=str(ret),steps=total,
                            bumps=sum(z["bumps"] for z in rows),weights=weights,tape=sha(path),
                            decisions=sha256(canonical(commands)).hexdigest()))
    ranking.sort(key=lambda t:(-t["wins"],-Decimal(t["return_sum"]),t["bumps"],t["steps"],t["point"]))
    chosen,seen_w,seen_d = [],set(),set()
    for pos,row in enumerate(ranking,1):
        if row["weights"] in seen_w or row["decisions"] in seen_d:
            continue
        seen_w.add(row["weights"])
        seen_d.add(row["decisions"])
        if len(chosen)<5:
            f=EXP/row["point"]
            cfg=obj(f/"summary.json")["config"]
            chosen.append(dict(id=f"M{len(chosen)+1}",position=pos,**row,config=cfg,
                               summary_sha256=sha(f/"summary.json"),replay_sha256=sha(f/"dev-native-cpu-replay.json")))
    require(len(chosen)==5 and chosen[0]["weights"]==obj(EXP/"verified-target.json")["weights"],"Selection")
    save_once(OUT/"dev-scores.json",all_scores)
    save_once(OUT/"dev-ranking.json",ranking)
    file=OUT/"selection.json"
    timestamp=obj(file)["utc"] if file.exists() else datetime.now(timezone.utc).isoformat()
    result=dict(utc=timestamp,protocol=PROTOCOL,code=sha(Path(__file__)),dev=bank,source=hashes,
                versions={"python":sys.version,**{n:version(n) for n in ("torch","numpy","scipy")}},
                scanned=len(files),score_histogram={str(k):v for k,v in sorted(Counter(all_scores.values()).items())},
                eligible=len(ranking),distinct_dev_policies=len(seen_d),ranking=sha(OUT/"dev-ranking.json"),
                scores=sha(OUT/"dev-scores.json"),checkpoints=chosen)
    save_once(file,result)
    save_once(OUT/"selection.sha256.json",{"selection.json":sha(file)})
    print("locked",sha(file),"count",len(files),len(ranking),len(seen_d))
    for rec in chosen:
        print(rec["id"],rec["phase"],rec["position"],rec["wins"],rec["return_sum"],rec["bumps"],rec["steps"],rec["point"],rec["weights"])


if __name__=="__main__":
    require(not sys.argv[1:],"No evaluation flags accepted")
    freeze()
