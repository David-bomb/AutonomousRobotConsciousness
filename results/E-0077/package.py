from pathlib import Path
import shutil
import zipfile
from native import HERE,RUNS,read,save,sha

def compress(path,files):
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in sorted(set(files)):
            if f.is_file():z.write(f,f.relative_to(HERE))
    return path.stat().st_size

def main():
    w=Path.cwd()/"projects/blind-navigation-landmarks/work/steiner/attempt-1"
    r=read(HERE/"results.json")
    for k in ("hypothesis.md","protocol.md","review-response.md","results.json","result.md","freeze.json"):
        shutil.copyfile(HERE/k,w/k)
    src=list(HERE.glob("*.py"))+list(HERE.glob("*.md"))+[HERE/"source-lock.json",HERE/"freeze.json",RUNS/"LS02U/initial.pt",RUNS/"LS03T/model.pt"]
    src+=list((HERE/"verifier").rglob("*.md"))+list((HERE/"verifier").rglob("*.json"))+list((HERE/"verifier").rglob("*.py"))
    src+=list((HERE/"verifier/V77-REPEAT-1").glob("*.jsonl"))
    dataparts=[[],[],[]]
    for phase in RUNS.iterdir():
        group=0 if phase.name.startswith("LS01") else 1 if phase.name.startswith("LS03") else 2
        dataparts[group] += list(phase.glob("*.json"))+list(phase.glob("*.jsonl"))+list(phase.glob("*.txt"))
    bundles=["ls-code-weights.zip","ls-held.zip","ls-fit.zip","ls-dev.zip"]
    sizes=[compress(w/k,files) for k,files in zip(bundles,[src,*dataparts])]
    assert max(sizes)<2_000_000 and sum(sizes)<5_600_000
    h=r["held"];score=lambda phase:r["dev"][phase]["success"]
    msg=(f"На {h['eligible_maps']} held-T01 точность первого хода с одинаковым весом карт I/S "
         f"{100*h['mass']['I']:.3f}/{100*h['mass']['S']:.3f}%, множества изменились на {len(h['changed_maps'])} картах. "
         f"На полной E18-dev до RL U/I/S {score('LS02U')}/{score('LS02I')}/{score('LS02S')}, после 400 пар T01 и CUDA "
         f"{score('LS04U')}/{score('LS04I')}/{score('LS04S')}.")
    hypothesis=dict(id="h-shared-road-landmark",kind="hypothesis",
       text="Третий известный проходимый адрес способен изменить путь к прежней цели, когда две ветви совместно используют дорогой неизвестный участок.",
       refs=[],files=["hypothesis.md","protocol.md","review-response.md"],details=dict(status="awaiting_verification",parents=[],
       scope="Три различных терминала, положительные целочисленные стоимости, разрешённые T01 и E18-dev.",
       assumptions=["Геометрическая компактность видимых адресов может служить предположением о скрытых дорогах."],
       predictions=["Средняя по картам истинная масса S–I ≥+1 п.п., маска различается на ≥16 held-картах.",
       "Финальная S ≥66/100, минимум 2 сверх I и 1 сверх исходного S."],falsifiers=["Недобор отдельного численного порога."],
       support=[],against=[],alternatives=["Комнаты и обходные петли допускают более быстрый индивидуальный путь.",
       "Выбор ресурсной цели и направленная маска могут изменить связь между прогнозом кратчайшего хода и финишем."],
       verification=[],uncertainty="Истинные дороги и запасы не определены публичными координатами ориентиров.",
       change="Регистрация до LS00.",next=["Сопоставить пределы геометрической модели с независимым повтором штатных поездок."]))
    experiment=dict(id="x-steiner-physical",kind="experiment",text=msg,refs=[hypothesis["id"]],
       files=["result.md","results.json","freeze.json",*bundles],details=dict(state="executed",
       method="Перебор деревьев и физические контрпримеры; метрика трёх терминалов с объединением всех допустимых первых ходов; held BFS при общем адресе; отдельный нативный CUDA REINFORCE; общая последняя сеть.",
       reproduce="Из лаборатории запустить C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0077/replay_dev.py. Сверка исходов и учебного расписания в analyze.py.",
       weights_sha256=r["freeze"]["weights_sha256"],root=str(HERE),hashes={a:sha(w/a) for a in bundles}))
    save(w/"submission.json",dict(summary=msg,records=[hypothesis,experiment],next=["Передать директору исходы первичных порогов и независимый LS05."]))
if __name__=="__main__":main()

