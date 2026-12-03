"""Preserve the protocol, primary records and source hashes for the lab submission."""
import json,shutil,zipfile
from pathlib import Path
from common68 import HERE,RUN,read,rows,save
from run68 import dataset


def archive(dest,items):
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(items)):z.write(p,p.relative_to(HERE))


def main():
    work=Path("projects/blind-navigation-generators/work/history/attempt-1")
    assert (work/"attempt.key").exists()
    for f in ("protocol.md","results.md","handoff-manifest.json","review.md"):
        shutil.copyfile(HERE/f,work/f)
    files=list((RUN/"H-S").glob("*.json"))+list((RUN/"H-D").glob("*.jsonl"))+list((RUN/"H-F").glob("*.jsonl"))
    files.extend([RUN/"H00/episodes.jsonl",RUN/"H-X/maps.jsonl"])
    files.append(RUN/"H-P/failure.txt")
    for phase in ("H00","H-M","H-P","H-P1","H-A","H-X","H-IP","H-IT","H-D","H-RP","H-RT","H-F"):
        files.extend(p for p in (RUN/phase).glob("*.json") if not p.name.startswith("episodes-"))
    files+=list(HERE.glob("*review*.md"))+[HERE/"proof.md"]+list((HERE/"verifier").glob("*.md"))
    files+=list((HERE/"verifier").glob("V68-*.json"))+list((HERE/"verifier/V68-REPEAT-1").glob("*.*"))
    archive(work/"primary.zip",files)
    archive(work/"weights-and-code.zip",[RUN/"H-RT/frozen.pt",RUN/"H-IT/order.pt",RUN/"H-IT/unordered.pt",*HERE.glob("*.py")])
    data=dataset()+[(RUN/"H-X",r) for r in rows(RUN/"H-X/maps.jsonl")]
    with zipfile.ZipFile(work/"data-index.zip","x",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("records.jsonl","\n".join(json.dumps(dict(path=(d/(r["name"]+".npz")).relative_to(HERE).as_posix(),sha256=r["sha"])) for d,r in data)+"\n")
    dev=read(RUN/"H-D/result.json");final=read(RUN/"H-F/result.json")["ppo"]
    diag=read(RUN/"H-S/diagnostics.json");allg=diag["all"];amb=diag["ambiguity"]
    statement=(f"На отдельных {diag['maps']} T01-fit пригодны {allg['accepted']}/{allg['n']} префиксов, "
        f"истинный старт в множестве {allg['actual_starts_in_set']}, последний тип {allg['actual_type_in_set']}. "
        f"Неоднозначных {amb['accepted']}, Brier порядка {amb['order']['brier']}, контроля {amb['unordered']['brier']}. "
        f"E18-dev G05 63, порядок {dev['order']['score']}, без порядка {dev['unordered']['score']}, PPO {final['score']}.")
    hid="h-history-minimum-covered-walk-v1";sub=dict(summary=statement,records=[
        dict(id=hid,kind="hypothesis",text="При тех же обязательных рёбрах порядок минимального покрывающего обхода позволяет точнее прогнозировать последний сервис и улучшить физический выбор.",refs=[],files=["protocol.md","review.md"],
            details=dict(status="awaiting_verification",parents=[],assumptions=["Форма памяти совместима с фактическим маршрутом; произвольные повторы и скрытые ресурсы отделены от минимальной геометрической модели."],
            scope="T01-fit и E18-dev 100. Один BlindView при выводе.",
            predictions=["Охват ≥15%, включение истинных старта и последней службы 100%, преимущество Brier ≥0,01 на неоднозначных префиксах, до RL ≥1 финиш сверх контроля, после PPO ≥1 к самому себе."],
            falsifiers=["Промах широких множеств или результат ниже соответствующего установленного порога."],support=[],against=[],alternatives=["Наблюдаемые поездки делают повторные объезды; одинаковая память совместима с разными порядками последнего сервиса."],
            verification=[],uncertainty="Оценка относится к зафиксированному распределению поездок G05 и деревьям допустимых центров.",
            change="Геометрическая и вероятностная части испытаны раздельно.",next=["Проверить поведение при неминимальных покрытиях на публичных train-префиксах."])),
        dict(id="x-history-cover-order",kind="experiment",text=statement,refs=[hid],
            files=["results.md","primary.zip","weights-and-code.zip","data-index.zip","handoff-manifest.json"],
            details=dict(state="executed",method="Публичное дерево, фиксированный последний тик, контроль тех же покрытий без порядка, истинные метки исключительно на T01, PPO на 200 отдельных картах.",
                reproduce="& C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0068/replay_dev.py --out C:/Users/David/University/Diplom/results/E-0068/verifier/new-dev-replay"))],
        next=["Проверить, может ли воспроизводимый контролируемый префикс уменьшить неоднозначность происхождения."])
    save(work/"submission.json",sub);print([(p.name,p.stat().st_size) for p in work.glob("*.zip")])


if __name__=="__main__":main()
