"""Сверка пяти зарегистрированных повторов с первичными dev-журналами без симуляции."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results"
DEV = RESULTS / "E-0018/data/dev.jsonl"
DEV_SHA = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
RUNS = (
    ("E21-H14a", HERE / "H14a", "E-0021/gating", "runs/H11-r1/teacher.pt", "runs/H11-r1/tau-90.jsonl", "H11-r1, tau=0.90"),
    ("E21-H14b", HERE / "H14b", "E-0021/gating", "runs/H12/frozen.pt", "runs/H12/rl-04.jsonl", "H12, RL04"),
    ("E24-L04", RESULTS / "E-0024/evaluation/L04", "E-0024", "runs/L02/frozen.pt", "runs/L02/rl-04.jsonl", "E24-L02, RL04"),
    ("E21-G06", HERE / "G06", "E-0021/conditional", "runs/G05-u12.pt", "runs/G05-u12-dev.jsonl", "G05-u12"),
    ("E21-L06", HERE / "L06", "E-0021/learned-frontier", "runs/E21-L04/u16.pt", "runs/E21-L05/u16.jsonl", "E21-L05-u16"),
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def main():
    require(digest(DEV) == DEV_SHA, "Версия dev")
    expected_order = [(row["name"], row["family"]) for row in rows(DEV)]
    require(len(set(expected_order)) == len(expected_order) == 100, "Состав dev")
    handoff = json.loads((RESULTS / "E-0021/conditional/runs/G06-handoff.json").read_bytes())
    require(handoff["selected"] == "G05-u12" and handoff["dev_sha256"] == DEV_SHA, "Выбор G05")
    for path, sha in handoff["artifacts"].items():
        require(digest(RESULTS / "E-0021/conditional" / path) == sha, "Переданные файлы G06")
    summary, traces = {}, {}
    for name, run, branch, weights, ref, tag in RUNS:
        directory = RESULTS / branch
        meta = json.loads((run / "inputs.json").read_bytes())
        result = json.loads((run / "result.json").read_bytes())
        pins = meta["sources"] if name == "E24-L04" else meta["registration"]["sha256"]
        require(all(digest(RESULTS / p) == s for p, s in pins.items()), f"{name}: хеши входов")
        for module, expected in meta["physics"].items():
            require(digest(ROOT / "maze" / (module + ".py")) == expected, f"{name}: физика")
        weights_path = directory / weights
        trace_path = run / "outcomes.jsonl"
        resolved_pins = {(RESULTS / path).resolve(): sha for path, sha in pins.items()}
        require(resolved_pins[weights_path.resolve()] == digest(weights_path) and
                resolved_pins[(directory / ref).resolve()] == digest(directory / ref), f"{name}: привязка файлов")
        require(meta["dev_sha256"] == DEV_SHA and digest(trace_path) == result["outcomes_sha256"],
                f"{name}: хеш набора или трасс")
        replay, source = rows(trace_path), rows(directory / ref)
        require([(row["name"], row["family"]) for row in replay] == expected_order and
                [(row["name"], row["family"]) for row in source] == expected_order, f"{name}: состав журнала")
        matched = 0
        for actual, expected in zip(replay, source, strict=True):
            fields = ["name", "family", "moves", "status", "success", "steps"]
            fields.extend(k for k in ("refuels", "repairs", "active") if k in expected and k in actual)
            matched += all(actual[k] == expected[k] for k in fields)
            require(len(actual["moves"]) == actual["steps"] and set(actual["moves"]) <= set("01234567")
                    and actual["success"] == int(actual["status"] == "SUCCESS"), f"{name}: команда или исход")
        score = sum(row["success"] for row in replay)
        require(score == result["score"] and matched == result["matches"] and result["maps"] == 100, name)
        traces[name] = replay
        summary[name] = dict(snapshot=tag, weight=weights_path.relative_to(ROOT).as_posix(), weights_sha256=digest(weights_path),
                             reference=(directory / ref).relative_to(ROOT).as_posix(), reference_sha256=digest(directory / ref),
                             output=trace_path.relative_to(ROOT).as_posix(), outcomes_sha256=digest(trace_path),
                             inputs_sha256=digest(run / "inputs.json"), result_sha256=digest(run / "result.json"),
                             maps=len(replay), score=score, matches=matched, commands=sum(r["steps"] for r in replay),
                             status=dict(Counter(r["status"] for r in replay)),
                             previously_completed_independent_replay=(name == "E24-L04"))
    pairs = list(zip(traces["E21-H14a"], traces["E21-H14b"], strict=True))
    analysis = dict(dev_sha256=DEV_SHA, results=summary, H11_to_H12=dict(
        changed_trajectories=sum(a["moves"] != b["moves"] for a, b in pairs),
        gains=sum(a["success"] < b["success"] for a, b in pairs),
        losses=sum(a["success"] > b["success"] for a, b in pairs)))
    output = HERE / "verify2-results.json"
    if output.exists():
        require(json.loads(output.read_bytes()) == analysis, "Сохранённый вердикт изменился")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: (v["score"], v["matches"], v["commands"]) for k, v in summary.items()}))
    print(digest(output))


if __name__ == "__main__":
    main()
