import importlib,json,shutil
from pathlib import Path
from zipfile import ZipFile
from common import HERE,RUN,read,write,restore,sha

def main():
    src=HERE/"release";dest=RUN/"mandatory-descent/critical-fuel";work=HERE.parent/"work/critical-fuel/attempt-1";work.mkdir(exist_ok=True,parents=True)
    m=read(src/"manifest.json")
    for k,h in m["files"].items():assert sha(src/k)==sha(dest/k)==h,k
    for k in ("complete.zip","manifest.json"):assert sha(src/k)==sha(dest/k)
    for folder in (src,dest):
        for k in ("complete.zip","raw.zip","features.zip","components.zip"):
            with ZipFile(folder/k) as z:assert z.testzip() is None
    ev=read(src/"evaluation.json");pub=importlib.import_module("results.RL90-2steps.mandatory-descent.critical-fuel.control")
    assert Path(pub.__file__).resolve()==(dest/"control.py").resolve()
    cfg=read(dest/"choice.json") if (dest/"choice.json").exists() else dict(heads=read(dest/"heads.json")["heads"],threshold=.15,terminal_head=read(dest/"terminal-fit.json")["terminal_head"])
    ctrl=pub.load(json.dumps(cfg));checked=0
    with ZipFile(dest/"raw.zip") as z:
        for name in z.namelist():
            if not name.startswith("returns-233/"):continue
            for e in json.loads(z.read(name))["events"]:
                v=restore(e["obs"]);old=tuple(e["old"])
                p=pub.prediction(v,old,cfg["heads"]["full"])
                assert len(p)==8 and max(abs(float(a)-b) for a,b in zip(p,e["p"]))<1e-8
                assert int(ctrl.scores(v,old).argmax())==pub.action(v,old,p,cfg["threshold"],cfg["terminal_head"])
                checked+=1
            if checked>=8:break
    assert checked>0
    write(work/"publication.json",dict(lab=str(src),diplom=str(dest),files=len(m["files"])+2,
        complete=sha(dest/"complete.zip"),archives={k:sha(dest/k) for k in ("raw.zip","features.zip","components.zip")},
        verified_crc_per_mirror=4,deployed=pub.__file__,actual_ordinary_agreements=checked))
    cal=read(src/"calibration.json");z=cal["methods"];t=ev["terminal"]["fit"]
    summary=(f"Специализированная модель для доказанно обязательной первой заправки. На {z['full']['geometries']} независимых калибровочных геометриях Brier составил {z['full']['brier']:.5f} против {z['grammar']['brier']:.5f} у чистой грамматики. "
        f"На {t['geometries']} учебных картах собрано {t['pairs']} пар реальных поездок, {t['rescue']} спасений и {t['loss']} потерь. ")
    if len(ev["cold_nets"])==2:
        a=sum(ev["stages"][i]["methods"]["main"]["success"] for i in ("101","102"));b=sum(ev["stages"][i]["methods"]["w9"]["success"] for i in ("101","102"))
        summary+=f"На двух свежих сотнях main {a}/200, W9 {b}/200, парные изменения {ev['cold_nets']}. "
        summary+="Критерий +4 без проигрыша обеих сотен "+("достигнут." if ev["qualified"] else "не достигнут.")
    else:summary+="Остановка до двух свежих сотен по регистрации."
    s="source-critical-fuel-v1";a="experiment-critical-geometry-v1";b="experiment-critical-returns-v1";c="experiment-critical-public-v1"
    records=[dict(id=s,kind="source",text="Зеркала обученных весов, независимых проверок, исходных размеченных префиксов и полных контрфактических действий.",refs=[],
        files=["plan.md","registration.json","manifest.json","publication.json","cross-check.json"],details=dict(source_type="local_artifact",locator=str(dest/"complete.zip"),sha256=sha(dest/"complete.zip"),
        family="mandatory-first-fuel-descent",scope="Свежие геометрии с симметрийным исключением ранее известных данных; период расхода исправности 2."))]
    def exp(id,txt,files,meth,repro,scope):
        records.append(dict(id=id,kind="experiment",text=txt,refs=[s],files=files,details=dict(state="executed",method=meth,reproduce=repro,scope=scope)))
    exp(a,"Контроль калибровки и абляция обучения только на префиксах W9. "+summary,
        ["calibration.json","action-analysis.json","model-audit.json","freeze.json"],
        "Обучение остаточной вероятности по всем геодезическим ходам, независимым картам учителя и префиксам собственного ученика. По одному суммарному весу на геометрию.",
        "В порядке README запустить samples.py, arrays.py, learner.py pre/full/calibrate, затем metrics.py и audit_model.py.",
        "201–228 обучение, 229–232 отдельные карты калибровки, несколько правильных направлений на одном наблюдении.")
    exp(b,summary,["terminal-fit.json","evaluation.json","README.md"],
        "Физические пары из точно одного и того же обычного снимка, вплоть до терминального статуса; затем обычные полномаршрутные решения зарегистрированных вариантов.",
        "В порядке README выполнить returns.py, autonomous.py, audit_rides.py и evaluate.py.",
        "233–240 для однократного вмешательства, 103 для порога, 101/102 для внутренней проверки после заморозки согласно регистрации.")
    exp(c,"Известные показания предыдущего хода и все истинные допустимые сокращения проверены по отдельному графу. Прогнозы развёрнутого решения совпали с сохранёнными обычными снимками.",
        ["model-audit.json","evaluation.json","publication.json"],
        "Пересчёт по соседям с угловыми ограничениями, проверка датчиков, запасов, обслуживания и последовательности публичных вызовов; независимая арифметика весов.",
        "check_data.py, audit_model.py, audit_rides.py terminal/natural и проверка опубликованного модуля по submission.py.",
        "Публичная память и единственная предыдущая пара датчиков. Состояния скрытой карты используются для независимой разметки и проверки физики.")
    records.append(dict(id="hypothesis-critical-learner-v1",kind="hypothesis",text="При строго обязательной заправке специализированное обучение калибровке по собственным состояниям робота может уменьшить риск ложного вмешательства и перенести часть выигрыша учителя на реальные поездки.",
        refs=[s,a,b,c],files=["plan.md","evaluation.json"],
        details=dict(status="new",parents=[],assumptions=["После публичного доказательства порядка первым ограничением выступает возможность достигнуть F с запасом 0–1."],
            predictions=["Остаточная коррекция уменьшит ошибку вероятности истинного спуска и повысит долю завершений с сохранением прежних успешных карт."],
            falsifiers=["Преимущество не выдерживает отдельной проверки или реальные потери сводят на нет спасения."],support=[],against=[],alternatives=["Данных полной памяти и двух показаний недостаточно выбрать между скрытыми путями, либо кратчайший путь к F ухудшает возможность ремонта."],
            verification=[],scope="Геометрически отделённые штатные карты с трудностями H1–H4 и расходом исправности через ход.",uncertainty="Парные изменения финиша редки. Независимость геометрий не устраняет калибровочный отбор коэффициента и различие семейств задач.",
            change="Первоначальная версия, критерий распространения зарегистрирован до собственных исходов.",next=["Оценивать передачу директору только по предварительно указанному правилу."])))
    for r in records:
        for name in r["files"]:
            if name!="publication.json":shutil.copy2(src/name,work/name)
    write(work/"submission.json",dict(summary=summary,records=records,next=["Решение по зарегистрированному порогу и полный архив переданы директору."]))
    print(summary,flush=True)
if __name__=="__main__":main()
