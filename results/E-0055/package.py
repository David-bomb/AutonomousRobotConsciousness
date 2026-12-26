from pathlib import Path
import shutil
import zipfile
from engine import HERE,OLD,RUNS,read,save,sha


def main():
    work=Path.cwd()/"projects/blind-navigation-structure/work/reverse/attempt-1"
    r=read(HERE/"results.json")
    for name in ("result.md","results.json","protocol.md","hypothesis.md","review-response.md","archive-manifest.json"):
        shutil.copyfile(HERE/name,work/name)
    paths=list(HERE.glob("*.py"))+list((HERE/"evaluation").glob("*.md"))
    paths+=[HERE/k for k in ("code-lock.json","selection.json","budget.json","train-curve.csv","learning-curves.png")]
    for phase in ("RV00","RV01X","RV01Y","RV03A","RV03R"):
        paths+=list((RUNS/phase).glob("*"))
    n=r["budget"]["N"]
    for arm in "AR":
        paths+=[RUNS/f"RV01{arm}/u-0001"/name for name in ("metrics.json","episodes.jsonl","indices.json","actor.pt")]
        endphase="RV02A" if arm=="A" else "RV02R1"
        paths+=[RUNS/endphase/f"u-{n:04}/actor.pt",RUNS/endphase/"summary.json",RUNS/endphase/"updates.jsonl"]
    paths+=[RUNS/"RV02R/error.txt",RUNS/"RV02R/updates.jsonl",RUNS/"RV02R/u-0096/metrics.json",HERE/"recovery.md",HERE/"recovery-lock.json"]
    with zipfile.ZipFile(work/"reverse-evidence.zip","w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in sorted(set(paths)):
            if p.is_file():
                z.write(p,p.relative_to(HERE))
    assert (work/"reverse-evidence.zip").stat().st_size<=2_000_000
    dev=r["dev"];ta=r["train"]["A"]["total"];tr=r["train"]["R"]["total"]
    msg=(f"Обе ветви E-0055 завершили по {n} обновлений коллекторов и {ta['adam_steps']} шагов Adam. "
         f"Прямой рукав исполнил {ta['tail']} автономных команд, обратный {tr['prefix']} команд свидетеля и {tr['tail']} автономных. "
         f"На штатной E18-dev со старта A исходный G05 дал {dev['RV00']['success']}/100, прямой PPO {dev['RV03A']['success']}/100, "
         f"обратная программа {dev['RV03R']['success']}/100. Заморожен {r['chosen']['phase']} для RV04.")
    hyp=dict(id="h-reverse-native-tail",kind="hypothesis",text="Учебные начала на достижимом префиксе свидетеля повышают полный физический финиш от A относительно прямого PPO.",
       refs=[],files=["hypothesis.md","protocol.md","review-response.md"],details=dict(status="awaiting_verification",
       parents=[],assumptions=["Каждая промежуточная точка является состоянием настоящей среды с непрерывной памятью и запасами."],
       scope="Два рукава одной PPO-сети и общего списка карт T01. Оценка с A на E18-dev.",
       predictions=["R−A ≥2 на полной dev-сотне и R ≥63.","Рост доли сырых финишей на хвостах R в первой четверти."],
       falsifiers=["Недобор хотя бы одного из двух порогов полного dev."],support=[],against=[],alternatives=["Свидетель создаёт благоприятную геометрию памяти и запасы, недоступные самостоятельному актору на тех же картах."],
       verification=[],uncertainty="Фиксированная dev-сотня и один порядок карт. Отдельный эффект сортировки глубин не идентифицирован.",
       change="Предсказание до начала RV00.",next=["Независимо проверить RV04 на выбранном финальном снимке."]))
    exp=dict(id="x-reverse-comparison",kind="experiment",text=msg,refs=[hyp["id"]],
       files=["result.md","results.json","archive-manifest.json","reverse-evidence.zip"],
       details=dict(state="executed",method="Пары нативных T01-эпизодов на одних картах с равными бюджетами Adam. В R подлинный префикс свидетеля и PPO на автономном хвосте, в A весь путь автономен.",
       reproduce="Из лаборатории & C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0055/analyze.py. Воспроизведение RV04 описано в evaluation/handoff.md.",
       evidence_sha256=sha(work/"reverse-evidence.zip"),weights_sha256=r["chosen"]["weights_sha256"],root=str(HERE)))
    save(work/"submission.json",dict(summary=msg,records=[hyp,exp],next=["Сверить независимые 100 траекторий и обслуживание RV04, сопоставить с зарегистрированным прогнозом."]))


if __name__=="__main__":
    main()
