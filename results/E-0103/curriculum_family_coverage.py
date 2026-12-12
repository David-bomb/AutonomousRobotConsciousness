"""Сравнить число доступных учебных геометрий и освоение одинаковых семейств на разных выборках."""
from collections import Counter, defaultdict
from pathlib import Path
from protocol import DEV, HERE, course, digest, read
from frontier_data import FOLDER

OUT = HERE/"curriculum-family-coverage"


def main():
    files = ("elite-initialization/data-registration.json","native-archive-256/result.json","achieved-goals/sources.json",
             "long-achieved/pairs.json","service-goal-holdout/pairs.json","release-curriculum/tasks.json",
             "through-service-course/coverage.json","service-specialists/result.json")
    spec=dict(driver=digest(Path(__file__)),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              dev=digest(DEV),sources={k:digest(HERE/k) for k in files},design="Count distinct native training parents behind each "
              "course, not decorated tasks, rotations or repeated episodes. Separately count single greedy train/held/dev "
              "wins of the frozen online34 leader and online33 broad candidate, plus descriptive 345-policy dev coverage. "
              "Compare only fixed family aggregates; there are no new policy actions or evaluation examples for learning.")
    course.register(OUT/"registration.json",spec)
    train=read(FOLDER/"train.json")["native"]
    held=read(FOLDER/"probe.json")["native"]
    ids={r["task_id"]:r["family"] for r in train}
    out=defaultdict(Counter)
    def parents(label,items):
        distinct=set(items)
        assert distinct<=ids.keys()
        for tid in distinct: out[ids[tid]][label]+=1
    for r in train: out[r["family"]]["train"]+=1
    parents("old_native_positive",read(HERE/files[0])["parents"])
    parents("current_native_positive",read(HERE/files[1])["best"])
    parents("achieved", (r["task"] for r in read(HERE/files[2]).values()))
    parents("paired_distance",read(HERE/files[3])["train"])
    parents("paired_service",read(HERE/files[4])["train_pairs"])
    release=read(HERE/files[5])
    parents("causal_release_fit",release["cases"].keys()-set(release["held"]))
    coverage=read(HERE/files[6])["by_family"]
    for f,stats in coverage.items(): out[f].update(dev=stats["maps"],ever_345=stats["ever"])
    folders=read(HERE/"service-specialists/registration.json")["actors"]
    for k in ("leader34","candidate1"):
        root=HERE/"service-specialists"/k
        subsets={"train":(train,[r for f in sorted((root/"train").glob("*.json")) for r in read(f)]),
                 "held":(held,[r for f in sorted((root/"held").glob("*.json")) for r in read(f)]),
                 "dev":(course.assess_rows("dev"),read(HERE/folders[k]["path"]/"dev/rides.json"))}
        for label,(rows,records) in subsets.items():
            groups={r["name"]:r["family"] for r in rows}
            assert groups.keys()=={r["name"] for r in records}
            for r in records: out[groups[r["name"]]][k+"_"+label]+=r["success"]
    assert sum(r["old_native_positive"] for r in out.values())==428
    assert sum(r["paired_distance"] for r in out.values())==442
    assert sum(r["candidate1_train"] for r in out.values())==341
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),families=out))
    for f,c in sorted(out.items()): print(f,{k:c[k] for k in ("old_native_positive","current_native_positive","paired_distance",
           "paired_service","leader34_train","candidate1_train","leader34_dev","candidate1_dev","ever_345")},flush=True)


if __name__=="__main__":
    main()
