"""Зарегистрированные учебные пулы для парного обучения и проверки лент."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "E-0101"
sys.path.insert(0, str(OLD))
import course
from common import DEV, digest, read
from episodes import BlindView
from families import collect_bank

CFG = dict(method="grpo", lr=.0001, batch=48, epsilon=[.15, .15])


def curriculum():
    originals = {r["name"]: r for r in course.bank("train") + collect_bank()}
    blocks = []
    sources = {}
    for phase in ("grpo-mixed-low", "grpo-adaptive-distance"):
        folders = sorted((OLD / phase).glob("b[0-9][0-9][0-9]*"))
        assert len(folders) == (5 if phase == "grpo-mixed-low" else 7)
        for folder in folders:
            plan = read(folder / "plan.json")
            maps = dict(originals)
            for name in ("plan.json", "current-maps.json", "short-maps.json"):
                file = folder / name
                if file.exists():
                    sources[file.relative_to(OLD).as_posix()] = digest(file)
                    if name != "plan.json":
                        maps.update((r["name"], r) for r in read(file))
            pools = [[maps[n] for n in plan[key]] for key in ("current", "review", "short")]
            assert all("train" in r["name"] for pool in pools for r in pool)
            assert plan["method"] == "grpo" and plan["lr"] == CFG["lr"] and plan["budget"] == course.BUDGET
            blocks.append((phase, plan["seed"], pools))
    return blocks, sources


def source_hashes():
    root = course.ROOT
    files = [HERE/"compare.py", OLD / "alternatives.py", OLD / "course.py", OLD / "route_length.py",
             OLD / "families.py", OLD/"legacy-evaluations.json", HERE/"paired_curriculum.py", course.START / "weights.pt", DEV,
             Path(sys.modules[BlindView.__module__].__file__)]
    inputs = ("E-0093/data/train.jsonl", "E-0095/data/train.jsonl", "E-0095/data/stage.jsonl",
              "E-0095/learning.py", "E-0095/runtime.py", "E-0095/series.py", "E-0095/block_restore.py", "E-0099/sampling.py",
              "E-0094/policy_impl.py", "E-0094/episodes.py", "E-0099/run.py", "E-0098/study.py", "E-0096/open_field.py",
              "E-0096/compare.py", "E-0095/common.py", "E-0018/audit/audit_splits.py", "E-0100/open_stage.py")
    files.extend(HERE.parent / p for p in inputs)
    files.append(Path(sys.modules[course.previous.excess_penalty.__module__].__file__))
    files.extend(root / "maze" / (name + ".py") for name in ("environment", "interface", "grid", "memory", "levels"))
    result = {p.resolve().relative_to(root).as_posix():digest(p) for p in files}
    if "results/E-0018/policy.py" not in result:
        raise ValueError("Unexpected BlindView implementation")
    return result


def expected_registration(*, before_sarsa_repair=False):
    original = HERE / "registration.json"
    registered = read(original)
    revision = HERE / "source-revision.json"
    if revision.exists():
        amendment = read(revision)
        if digest(original) != amendment["original_sha256"]:
            raise ValueError("Historical registration changed")
        registered["sources"].update(amendment["sources"])
    if not before_sarsa_repair:
        repair=read(HERE/"source-revision-v2.json")
        if digest(revision)!=repair["previous"]:
            raise ValueError("Previous E-0102 amendment changed")
        registered["sources"].update(repair["sources"])
        metrics=read(HERE/"source-revision-v3.json")
        if digest(HERE/"source-revision-v2.json")!=metrics["previous"]:
            raise ValueError("E-0102 source revision v2 changed")
        registered["sources"].update(metrics["sources"])
        review=read(HERE/"source-revision-v4.json")
        if digest(HERE/"source-revision-v3.json")!=review["previous"]:
            raise ValueError("E-0102 source revision v3 changed")
        registered["sources"].update(review["sources"])
    return registered
