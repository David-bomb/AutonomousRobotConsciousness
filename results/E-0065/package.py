from pathlib import Path
import shutil
import zipfile
from data import HERE,RUNS,read,save,sha


def archive(path,files):
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for file in sorted(set(files)):
            if file.is_file():z.write(file,file.relative_to(HERE))
    return path.stat().st_size


def main():
    work=Path.cwd()/"projects/blind-navigation-forest/work/model/attempt-1"
    r=read(HERE/"results.json")
    for k in ("hypothesis.md","protocol.md","review-response.md","result.md","results.json","freeze.json"):
        shutil.copyfile(HERE/k,work/k)
    paths=list(HERE.glob("*.py"))+list((HERE/"evaluation").glob("*.md"))
    paths+=list((HERE/"evaluation").glob("*independent.json"))+[HERE/"actor-lock.json",HERE/"freeze.json"]
    for root in RUNS.iterdir():
        if root.name in ("MT01","MT06"):continue
        paths+=list(root.glob("*.json"))+list(root.glob("*.jsonl"))
    paths+=[RUNS/"MT02T/model.pt",RUNS/"MT04T/model.pt"]
    attachments=["mt-evidence.zip","mt-fit-inputs.zip","mt-held-inputs.zip"]
    sizes=[archive(work/attachments[0],paths)]
    sizes += [archive(work/attachments[i+1],[RUNS/"MT01"/(split+".jsonl"),RUNS/"MT01/summary.json"])
              for i,split in enumerate(("train","held"))]
    assert max(sizes)<=2_000_000 and sum(sizes)<5_800_000
    score=lambda k:r["dev"][k]["success"]
    held=r["held"];accuracy=held["map_accuracy"]
    msg=(f"На {held['NLL_maps']} отложенных T01 NLL уменьшилась на {held['nll'][0]-held['nll'][1]:.5f} нат на неизвестную дверь. "
         f"Точность первого хода с равным весом карт {100*accuracy[0]:.2f}/{100*accuracy[1]:.2f}/{100*accuracy[2]:.2f}% для U/L/S. "
         f"На полном E18-dev до RL единичная, обученная и обученная с датчиками дали {score('MT03U')}/{score('MT03L')}/{score('MT03S')}. "
         f"После 512 пар нативных T01 итоговая MT05S дала {score('MT05S')}, те же веса с единичными проводимостями {score('MT05U')}, "
         f"без поправки датчиков {score('MT05X')}. G05 {score('G05')}, архив E38 {score('E38')}.")
    h=dict(id="h-tree-weighted-conditional",kind="hypothesis",text="Условная нормированная мера над полными помеченными остовами и совместные дальности улучшат вероятность топологии, первый ход и терминальный исход.",
           refs=[],files=["hypothesis.md","protocol.md","review-response.md"],details=dict(status="awaiting_verification",
           parents=[],scope="Точная плотность на совместимых древесных T01, физическая политика на всех 100 E18-dev.",
           assumptions=["На совместимой решётке неизвестные дороги описываются условным остовным деревом."],
           predictions=["NLL ниже равномерной не менее чем на .01 нат на дверь.","Точность первого хода ≥+1 п.п.","MT05S ≥63, ≥1 сверх своего старта и ≥1 сверх единичных проводимостей."],
           falsifiers=["Недобор отдельного фиксированного порога."],support=[],against=[],alternatives=["Скрытые циклы и неверное назначение станции сохраняют ошибку полного маршрута при хорошем локальном условном прогнозе."],
           verification=[],uncertainty="Фаза частичной решётки может согласоваться с наблюдением у карт вне класса деревьев.",
           change="Прогноз до MT00 и MT01.",next=["Независимо проверить полные трассы MT06 и вывод о порогах."]))
    e=dict(id="x-tree-weighted-physical",kind="experiment",text=msg,refs=[h["id"]],files=["result.md","results.json","freeze.json",*attachments],
           details=dict(state="executed",method="Проверка точным перебором; CUDA-обучение по минору лапласиана, ток первого выхода и восемь полных образцов Уилсона, парный нативный REINFORCE, общие финальные физические веса для абляций.",
           reproduce="Из лаборатории & C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0065/analyze.py. Один независимый MT06 описан в evaluation/handoff.md.",
           weights_sha256=r["freeze"]["weights_sha256"],root=str(HERE),hashes={k:sha(work/k) for k in attachments}))
    save(work/"submission.json",dict(summary=msg,records=[h,e],next=["Сопоставить независимый MT06 со всеми траекториями MT05S."]))


if __name__=="__main__":main()
