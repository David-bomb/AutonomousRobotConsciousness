"""Таблица освоения расстояний со сверкой номеров карт и исходов жадных поездок."""
import json
from pathlib import Path
from family_report import HERE, read, sha

ROOT=HERE/"family-frontier"
BANDS=("d2","d4","d8","d16","d32","native")

def exposure(snapshots):
    parent=HERE/"runs/grpo-g4-grpo-s95002-family-frontier"
    bank={b:{r["task_id"] for r in pool} for b,pool in read(ROOT/"train.json").items()}
    seen={b:set() for b in BANDS}
    result={}
    previous=0
    points=[p for p in snapshots if p.parent.parent==parent]
    if not points:
        return result
    with (parent/"groups.jsonl").open(encoding="utf-8") as tape:
        for path in points:
            summary=read(path.parent/"summary.json")
            for expected in range(previous+1,summary["groups"]+1):
                group=json.loads(tape.readline())
                assert group["group"]==expected
                kind=group["kind"]
                if kind in seen:
                    assert group["task"] in bank[kind]
                    seen[kind].add(group["task"])
            previous=summary["groups"]
            level=BANDS[summary["config"]["level"]]
            result[path.parent]=[len(seen[level]),len(bank[level])]
    return result

def main():
    probe=read(ROOT/"probe.json")
    permitted={b:{r["name"]:r for r in probe[b]} for b in BANDS}
    start=HERE/"baselines/grpo-95002"
    snapshots=[start]+sorted((HERE/"runs").glob("grpo-g4-grpo-s95002-family-*/*/frontier-probe.json"),
                             key=lambda p:(int(p.parent.name),p.parent.parent.name))
    coverage=exposure(snapshots)
    rows=[]
    for source in snapshots:
        path=source if source==start else source.parent
        if not (path/"frontier-probe.json").exists():
            continue
        receipt=read(path/"frontier-probe.json")
        summary=read(path/"summary.json")
        assert receipt["probe"]==sha(ROOT/"probe.json") and receipt["weights"]==summary["weights"]
        details={}
        lengths={}
        for band in BANDS:
            folder=path/"frontier-probe"/band
            trips=read(folder/"rides.json")
            layout=permitted[band]
            assert len(trips)==len(layout) and {r["name"] for r in trips}==set(layout)
            assert read(folder/"plan.json")["weights"]==summary["weights"]
            wins=sum(r["status"]=="SUCCESS" for r in trips)
            assert wins==receipt["scores"][band]["wins"]
            details[band]=[wins,len(trips)]
            if band=="native":
                for lo,hi in ((0,32),(33,64),(65,1000)):
                    selected=[r for r in trips if lo<=layout[r["name"]]["feasible_length"]<=hi]
                    lengths[str(lo)]=[sum(r["success"] for r in selected),len(selected)]
        c=summary.get("config",{})
        row=dict(branch=c.get("course","Исходный GRPO"),budget=c.get("budget",0),commands=summary.get("commands",0),
                 dev=summary["dev"],stage=summary["stage"],scores=details,native_lengths=lengths,
                 level=BANDS[c["level"]] if c.get("course")=="family-frontier" else None,
                 width=c.get("per_family"),weights=summary["weights"],replicate=c.get("replicate"),receipt=path.relative_to(HERE).as_posix(),
                 presented=coverage.get(path))
        rows.append(row)
    def pair(v):
        return f"{v[0]}/{v[1]}"
    md=["# GRPO на десяти семействах лабиринтов","",
        "Dev и зачёт навыков оцениваются на отдельных фиксированных сотнях. Расстояния проверяются на 40 ранее отложенных учебных геометриях. В диапазоне 17–32 присутствуют 39 задач. Столбец «Набор» у адаптивной ветви показывает доступное число геометрий на семейство текущей дистанции.","",
        "«Показано / банк» — сколько разных задач текущей дистанции предъявлено по её расписанию с начала адаптивной ветви. Полный знаменатель учитывает исходную достижимость при штатных запасах. Этот счётчик используется при остановке после исчерпания карт.","",
        "| Курс | Учебные команды | Ступень | Набор | Показано / банк | Dev | Зачёт навыков | 1–2 | 3–4 | 5–8 | 9–16 | 17–32 | Исходные | Исходные ≤32 / 33–64 / >64 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        name={"family-fixed":"Равномерный","family-frontier":"По дистанции"}.get(r["branch"],r["branch"])
        if r["replicate"]:
            name+=" (независимый повтор)"
        scores=" | ".join(pair(r["scores"][b]) for b in BANDS)
        groups=" · ".join(pair(r["native_lengths"][b]) for b in ("0","33","65"))
        url="../"+r["receipt"]+"/frontier-probe.json"
        observed=pair(r["presented"]) if r["presented"] else "—"
        md.append(f"| [{name}]({url}) | {r['commands']} | {r['level'] or '—'} | {r['width'] or '—'} | {observed} | {r['dev']}/100 | {r['stage']}/100 | {scores} | {groups} |")
    for path,content in ((ROOT/"blocks.json",json.dumps(rows,indent=2,ensure_ascii=False)),(ROOT/"results.md","\n".join(md)+"\n")):
        temp=path.with_suffix(".tmp")
        temp.write_text(content,encoding="utf-8")
        temp.replace(path)
    print([(r["branch"],r["budget"],r["dev"],r["level"],r["width"]) for r in rows[-3:]],flush=True)

if __name__=="__main__":
    main()
