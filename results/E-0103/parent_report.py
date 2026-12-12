"""Сверить освоение шести дистанций на одних и тех же 120 учебных геометриях."""
from collections import Counter
from pathlib import Path

from frontier_data import BANDS, FOLDER
from parent_tasks import OUT
from protocol import HERE, SEED, course, digest, read


def main():
    cases=read(OUT/"tasks.json")["selected"]
    ids={tid:b for group in cases.values() for case in group for b,tid in zip(BANDS,case["tasks"],strict=True)}
    by_name={r["name"]:ids[r["task_id"]] for pool in read(FOLDER/"train.json").values() for r in pool if r["task_id"] in ids}
    assert len(by_name)==720
    donor=HERE/"baselines"/f"grpo-{SEED}"
    passed={r["name"] for r in read(donor/"parent-train/rides.json") if r["success"]}
    results=[]
    def add(folder,label):
        source=folder/"parent-train/rides.json"
        rides=read(source)
        assert len(rides)==len(by_name) and set(by_name)=={r["name"] for r in rides}
        wins=Counter(by_name[r["name"]] for r in rides if r["success"])
        current={r["name"] for r in rides if r["success"]}
        p=read(folder/"summary.json")
        assert read(folder/"parent-train/plan.json")["weights"]==p["weights"]==digest(folder/"weights.pt")
        results.append(dict(branch=label,budget=p.get("config",{}).get("budget",0),dev=p["dev"],wins=wins,
            total=len(current),gained=len(current-passed),lost=len(passed-current),tape=digest(source)))
    add(donor,"GRPO до обучения")
    points=sorted((HERE/"runs").glob("*-parent-*/*/summary.json"),key=lambda f:(int(f.parent.name),f.parent.parent.name))
    for file in points:
        add(file.parent,read(file)["config"]["course"])
    course.register(OUT/"training-results.json",dict(completion=digest(OUT/"complete.json"),results=results,script=digest(Path(__file__))))
    lines=["# Подбор дистанции для каждой учебной геометрии","",
        "В каждой колонке дистанции знаменатель равен 120. Приобретения и потери считаются на всех 720 учебных стартах относительно донора. В колонке dev знаменатель равен 100.","",
        "| Расписание | Бюджет команд | 1–2 | 3–4 | 5–8 | 9–16 | 17–32 | Исходный старт | Сумма | Приобретено | Потеряно | Dev |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        values=[r["branch"],r["budget"],*(r["wins"][k] for k in BANDS),r["total"],r["gained"],r["lost"],r["dev"]]
        lines.append("| "+" | ".join(map(str,values))+" |")
    path=OUT/"results.md"
    content="\n".join(lines)+"\n"
    if path.exists():
        assert path.read_text(encoding="utf-8")==content
    else:
        path.write_text(content,encoding="utf-8")
    for r in results:
        print(r["branch"],r["budget"],r["total"],r["wins"]["native"],r["dev"],flush=True)


if __name__=="__main__":
    main()
