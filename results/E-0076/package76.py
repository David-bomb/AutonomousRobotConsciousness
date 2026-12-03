"""Build the separate formal submission with compact primary evidence and an index."""
import json,shutil,zipfile
from pathlib import Path
from common76 import HERE,RUN,read,rows,save
from run76 import dataset


def archive(dest,items):
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(items)):z.write(p,p.relative_to(HERE))


def main():
    work=Path("projects/blind-navigation-inference/work/prefix/attempt-1")
    assert (work/"attempt.key").exists()
    for f in ("protocol.md","hypothesis.md","results.md","handoff-manifest.json"):
        shutil.copyfile(HERE/f,work/f)
    files=list((RUN/"P-S").glob("*.json"))+list((RUN/"P-D").glob("*.jsonl"))+list((RUN/"P-F").glob("*.jsonl"))
    files.extend([RUN/"P00/episodes.jsonl",RUN/"P00/g05.jsonl",RUN/"P-X/maps.jsonl",RUN/"P-T/pairs.json"])
    for phase in ("P00","P-M","P-P","P-A","P-X","P-IP","P-IT","P-D","P-RP","P-RT","P-F","P-T"):
        files.extend(p for p in (RUN/phase).glob("*.json") if not p.name.startswith("episodes-"))
    files+=list((HERE/"evaluation").glob("*.md"))+list((HERE/"evaluation").glob("F76-*.json"))
    for d in (HERE/"evaluation").glob("*"):
        if d.is_dir() and ("repeat" in d.name.lower() or "P-V" in d.name or "F76-V" in d.name):files.extend(d.glob("*.*"))
    archive(work/"primary.zip",files)
    archive(work/"weights-and-code.zip",[RUN/"P-RT/frozen.pt",RUN/"P-IT/replay.pt",RUN/"P-IT/graph.pt",
        HERE/"prefix76.cpp",HERE/"prefix76.dll",HERE/"build.cmd",*HERE.glob("*.py")])
    data=dataset()+[(RUN/"P-X",r) for r in rows(RUN/"P-X/maps.jsonl")]
    with zipfile.ZipFile(work/"data-index.zip","x",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("records.jsonl","\n".join(json.dumps(dict(path=(d/(r["name"]+".npz")).relative_to(HERE).as_posix(),sha256=r["sha"])) for d,r in data)+"\n")
    dev=read(RUN/"P-D/result.json");final=read(RUN/"P-F/result.json")["ppo"]
    diag=read(RUN/"P-S/diagnostics.json");a=diag["all"];common=read(RUN/"P00/result.json")["pair"]["score"]
    statement=(f"На {a['n']} T01-fit сохранён истинный старт {a['replay']['contains']} раз, множество строго сократилось "
        f"{a['strict']} раз, доказуемый единичный старт {a['single']}. E18-dev G05 63, общий префикс {common}, "
        f"граф {dev['graph']['score']}, восстановление {dev['replay']['score']}, PPO {final['score']}.")
    hid="h-prefix-replay-origin-v1";sub=dict(summary=statement,records=[
        dict(id=hid,kind="hypothesis",text="Точное воспроизведение общего детерминированного префикса сокращает множество A и уточняет историю сервиса при одном текущем BlindView.",refs=[],files=["protocol.md","hypothesis.md"],
            details=dict(status="awaiting_verification",parents=[],assumptions=["Начальная фаза у обоих акторов совпадает и полностью не зависит от датчиков. Нерешённые варианты сохраняются."],
            scope="800 fit, 200 отдельных диагностических T01, 200 для RL и 100 E18-dev.",
            predictions=["Сужение ≥25% всех префиксов, сохранение фактического A 100%, +3 п.п. точности последнего типа на завершённых; ≥1 финиш к графу, после PPO ≥1 к себе."],
            falsifiers=["Потеря истинного A или недостижение соответствующего проспективного порога."],support=[],against=[],alternatives=["После переключения разные начальные клетки могут давать одинаковые совместимые следы.","Обязательный префикс ухудшает расход ресурса."],
            verification=[],uncertainty="Совместимый послефазовый геометрический суффикс не гарантирует его физическую осуществимость с реальными запасами.",
            change="Гипотеза проверена на исходном и парных физических контролях.",next=["Отделить цену начального правила от выигрыша узнаваемости старта и точности событий."])),
        dict(id="x-prefix-reconstruction",kind="experiment",text=statement,refs=[hid],
            files=["results.md","primary.zip","weights-and-code.zip","data-index.zip","handoff-manifest.json"],
            details=dict(state="executed",method="Полный повтор программы из допущенных кандидатов в доступной области, ограничение 48 стартов/32 команды, одинаковая первая фаза, парное обучение по восьми меткам E52, PPO на иных T01.",
                reproduce="& C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0076/replay_dev.py --out C:/Users/David/University/Diplom/results/E-0076/evaluation/new-dev-replay"))],
        next=["Проверить цену более информативного короткого движения при сохранении автономного контракта."])
    save(work/"submission.json",sub);print([(p.name,p.stat().st_size) for p in work.glob("*.zip")])


if __name__=="__main__":main()
