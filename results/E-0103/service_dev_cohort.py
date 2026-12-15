"""Сопоставление завершённых проверок dev после RL. Никаких новых заездов."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "service-followup"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, source):
    if not ok:
        raise ValueError(f"Расхождение в {source}")


def checked(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, path)
    return json.loads(data)


def sample(i, folder, p):
    require(folder.startswith("runs/") and len(Path(folder).parts) == 3 and ".." not in folder, folder)
    path = ROOT / folder
    proof = json.loads((path / "dev-native-cpu-replay.json").read_bytes())
    require(proof["branch"] == path.parent.name and str(proof["budget"]) == path.name, folder)
    require(proof["tape"] == p["tapes"]["dev"] and proof["weights"] == p["weights"]
            and sha((path / "weights.pt").read_bytes()) == p["weights"], folder)
    require(proof["all_records_equal"] and proof["dev"] == p["dev"] and proof["n"] == 100, folder)
    dev = checked(path / "dev/rides.json", proof["tape"])
    stage = checked(path / "stage/rides.json", p["tapes"]["stage"])
    commands = {x["name"]: x["commands"] for x in dev}
    wins = frozenset(x["name"] for x in dev if x["status"] == "SUCCESS")
    require(len(dev) == len(stage) == len(commands) == len({x["name"] for x in stage}) == 100, folder)
    require(len(wins) == p["dev"] and all(bool(x["success"]) == (x["name"] in wins)
            and x["steps"] == len(x["commands"]) for x in dev), folder)
    total = sum(map(len, commands.values()))
    require(total == p["commands_verified"] == proof["commands"], folder)
    require(sum(x["qualified"] for x in stage) == p["stage"], folder)
    rec = dict(phase=i, point=folder, score=p["dev"], branch=path.parent.name, weights=p["weights"],
               tape=proof["tape"], hist=dict(Counter(x["status"] for x in dev)),
               commands=total, stage_wins=sum(x["success"] for x in stage), stage_credit=p["stage"],
               won_commands=sum(len(commands[k]) for k in wins),
               limit_steps=sorted(x["steps"] for x in dev if x["status"] == "LIMIT"),
               set_hash=sha(json.dumps(sorted(wins)).encode()))
    return rec, commands, wins, proof["bank"]


def compare(last, score=49):
    data = (OUT / f"audit/through-{last}.json").read_bytes()
    audit = json.loads(data)["phases"]
    require(set(map(int, audit)) == set(range(80, last + 1)), "состав сводки")
    rows, by_name, success, banks, paths = [], {}, set(), set(), set()
    for i in range(80, last + 1):
        block = checked(OUT / f"audit/phase-{i}.json", audit[str(i)])
        require(block["phase"] == i, i)
        for folder, p in block["points"].items():
            if not p["online"] or p["dev"] != score:
                continue
            require(folder not in paths, folder)
            paths.add(folder)
            rec, tape, wins, bank = sample(i, folder, p)
            if not rows:
                by_name = {k: set() for k in tape}
                first_wins = wins
            require(by_name.keys() == tape.keys(), folder)
            for k, seq in tape.items():
                by_name[k].add(seq)
            rows.append(rec)
            success.add(wins)
            banks.add(bank)
    require(len(banks) == 1 and rows, "банк dev или нет совпадающих результатов")
    def count(k):
        return len({x[k] for x in rows})
    def span(k):
        nums = [x[k] for x in rows]
        return [min(nums), max(nums)]
    same = {k for k, s in by_name.items() if len(s) == 1}
    return dict(first=80, last=last, score=score, scope="Frozen post-RL snapshots with CPU replay, exact score. Align by dev name.",
                source=sha(data), tool=sha(Path(__file__).read_bytes()), snapshots=len(rows),
                branches=count("branch"), weight_sets=count("weights"), common_success_set=len(success) == 1,
                success_sets=len(success), shared_wins=len(frozenset.intersection(*success)),
                union_wins=len(frozenset.union(*success)), distinct_tapes=count("tape"),
                exact_commands_all=len(same), exact_commands_among_first_wins=len(same & first_wins),
                all_commands_range=span("commands"), won_commands_range=span("won_commands"),
                by_phase=Counter(str(x["phase"]) for x in rows), samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("last", type=int)
    parser.add_argument("--score", type=int, default=49)
    parser.add_argument("--save", action="store_true", help="Сохранить новую сводку без замены прежней")
    args = parser.parse_args()
    obj = compare(args.last, args.score)
    if args.save:
        output = OUT / f"dev-{args.score}-through-{args.last}.json"
        if output.exists():
            require(json.loads(output.read_bytes()) == obj, output)
        else:
            with output.open("x", encoding="utf-8", newline="\n") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
                f.write("\n")
    print(json.dumps({k: v for k, v in obj.items() if k != "samples"}))
