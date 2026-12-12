"""Перенос и забывание по 720 учебным стартам в сравнениях повторов и ориентаций."""
from collections import Counter
import json

from family_report import HERE, read, sha


def main():
    root=HERE/"greedy-retry"
    labels=read(root/"candidates.json")["labels"]
    lookup={item["name"]:(labels[item["id"]],item["band"],item["greedy"]["status"]=="SUCCESS")
            for p in (root/"calibration").glob("batch-*.json") for item in read(p)}
    assert len(lookup)==720
    rows=[]
    for f in (HERE/"runs").glob("*/*/train-720/result.json"):
        folder=f.parent.parent
        point=read(folder/"summary.json")
        measured=read(f.parent/"rides.json")
        plan=read(f.parent/"plan.json")
        assert plan["greedy"] and plan["weights"]==point["weights"]==sha(folder/"weights.pt")
        assert len(measured)==720 and {r["name"] for r in measured}==set(lookup)
        labels_won=Counter()
        bands={}
        retained=gained=lost=0
        for ride in measured:
            label,band,old=lookup[ride["name"]]
            win=ride["status"]=="SUCCESS"
            assert bool(ride["success"])==win
            retained+=old and win
            gained+=not old and win
            lost+=old and not win
            labels_won[label]+=win
            bands.setdefault(band,Counter()).update(before=int(old),after=int(win),n=1)
        assert retained+gained==read(f)["successes"] and retained+lost==469
        row=dict(course=point["config"]["course"],seed=point["config"]["seed"],budget=point["config"]["budget"],
                 dev=point["dev"],stage=point["stage"],train=retained+gained,gained=gained,lost=lost,
                 labels_won=labels_won,bands=bands,commands=point["commands"],weights=point["weights"],
                 tape=sha(f.parent/"rides.json"),receipt=folder.relative_to(HERE).as_posix())
        rows.append(row)
    rows.sort(key=lambda r:(r["seed"],r["budget"],r["course"]))
    md=["# Повторы и перенос на 720 учебных задачах","",
        "У исходного GRPO 469 финишей на 720. На 122 из 251 исходных неудач хотя бы одна случайная поездка достигла финиша. В последних столбцах показаны финиши новой жадной политики на этих двух подгруппах исходных неудач. Dev и зачёт навыков — отдельные сотни.","",
        "| Курс | Seed | Бюджет | Команды | Dev | Зачёт навыков | Учебные | Приобретено | Потеряно | С примером финиша (122) | Без примера (129) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        won=r["labels_won"]
        md.append(f"| [{r['course']}](../{r['receipt']}/summary.json) | {r['seed']} | {r['budget']} | {r['commands']} | {r['dev']}/100 | {r['stage']}/100 | {r['train']}/720 | {r['gained']} | {r['lost']} | {won['sample_025']+won['only_050']} | {won['no_sampled_finish']} |")
    for path,content in ((root/"results.md","\n".join(md)+"\n"),(root/"transfer.json",json.dumps(rows,indent=2))):
        temp=path.with_suffix(".tmp")
        temp.write_text(content,encoding="utf-8")
        temp.replace(path)
    print([(r["course"],r["budget"],r["dev"],r["gained"],r["lost"]) for r in rows[-4:]])


if __name__=="__main__":
    main()
