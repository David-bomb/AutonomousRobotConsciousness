import shutil,json,importlib
from pathlib import Path
from zipfile import ZipFile
from common import HERE,RUN,read,write,sha,restore,proposal
def main():
    src=HERE/"release";dest=RUN/"service-options/duration";work=HERE.parent/"work/duration/attempt-1";work.mkdir(exist_ok=True,parents=True)
    m=read(src/"manifest.json")
    for k,h in m["files"].items():assert sha(src/k)==sha(dest/k)==h
    for k in ("complete.zip","manifest.json"):assert sha(src/k)==sha(dest/k)
    for root in (src,dest):
        for k in ("complete.zip","components.zip","raw.zip"):
            with ZipFile(root/k) as z:assert z.testzip() is None
    lock=read(dest/"diagnostic-lock.json");trained=lock["eligible"];solver=importlib.import_module("results.RL90-2steps.service-options.duration.model")
    assert Path(solver.__file__).resolve()==(dest/"model.py").resolve()
    with ZipFile(dest/"raw.zip") as z:
        ev=next(r["event"] for p in z.namelist() if p.startswith("options-104/") and (r:=json.loads(z.read(p)))["event"])
    v=restore(ev["view"]);old=tuple(ev["previous"]);own,alt,x=solver.data(v,old)
    assert (own,alt)==(ev["own"],ev["alternative"]) and len(x)==len(solver.FEATURES)
    if trained:assert len(solver.load().scores(v,old))==8
    write(work/"publication.json",dict(lab=str(src),diplom=str(dest),mirror_files=len(m["files"])+2,complete=sha(dest/"complete.zip"),
        raw=sha(dest/"raw.zip"),components=sha(dest/"components.zip"),crc="Все три архива в обеих копиях",deployed=solver.__file__,
        trained=trained,deployed_input_reproduced=True))
    train=read(dest/"train-duration.json");held=read(dest/"internal-duration.json");c=lock["counts"]
    suc=lambda j,k:j["methods"][k]["counts"]["success"]
    summary=(f"На {train['branches']} первых учебных расхождениях из 1000 карт более длительное управление меняло финиш относительно одного хода на {c['with_duration_change']} геометриях. "
       f"На {held['branches']} независимых расхождениях среди 400 карт W9, 1, 2, 4, 8, до F и до F/R дали "
       +", ".join(str(suc(held,k)) for k in ("w9","one","two","four","eight","to_f","to_service"))+" финишей. ")
    if trained:
        cold=read(dest/"internal.json");summary+=f"Стационарный контроллер обучен; парные изменения на четырёх внутренних сотнях {cold['nets']}."
        if cold["qualified"]:
            summary+=" Последующие две сотни: "+str([read(dest/f"autonomous-{i}.json")["methods"]["all"]["net"] for i in (101,102)])+"."
    else:summary+="Минимальный порог четырёх геометрий для обучения не достигнут; автономные банки остались закрытыми."
    source=dict(id="source-service-duration-v1",kind="source",text="Зеркала исходного протокола, модели, физических наблюдений и полных действий всех зарегистрированных вариантов с контролем SHA-256.",
        refs=[],files=["publication.json","plan.md","pre-physical.json","banks.json","manifest.json"],
        details=dict(source_type="local_artifact",locator=str(dest/"complete.zip"),sha256=sha(dest/"complete.zip"),
            family="actual-duration-of-walk-grammar",scope="Полные поездки с расходом исправности через ход на отделённых учебных и внутренних геометриях."))
    def exp(id,text,files,method,reproduce,scope):
        return dict(id=id,kind="experiment",text=text,files=files,refs=[source["id"]],details=dict(state="executed",method=method,reproduce=reproduce,scope=scope))
    er=exp("experiment-duration-chain-v1",summary,["train-duration.json","internal-duration.json","diagnostic-lock.json"],
        "От одинакового действительного префикса W9 каждый вариант управлял фиксированное количество решений или до F/первого сервиса. Затем W9 доводила поездку до физического конца.",
        "Запустить branches.py для зарегистрированных номеров 104–117 согласно README; затем duration_table.py train и internal.",
        "Первая подходящая развилка карты, обязательная первая F и дальнейший ремонт; исходные геометрии и ресурсы.")
    ck=exp("experiment-duration-physics-v1","Отдельный физический граф подтвердил все исходы, сроки обслуживания, префиксы и фактические расстояния на первом разошедшемся ходу.",
        ["train-physics.json","internal-physics.json","mechanism.json"],
        "Повтор каждого полного пути на независимых правилах движения и расхода, проверка остановки контроллера по счётчику и станции, сверка настоящего начального движения после каждого отсечения.",
        "Запустить check_routes.py train, check_routes.py internal и analyze.py сразу после распаковки raw.zip или воспроизведения поездок.",
        "Учебные 104–113 и отдельные 114–117. Подсчёт первой F, первой R, следующей R после F и конечного B.")
    records=[source,er,ck]
    if trained:
        records.append(exp("experiment-duration-policy-v1","Стационарная оценка продолжения и две абляции проверены в реальных автономных эпизодах. "+summary,
            ["heads.json","choice.json","internal.json","model-audit.json"],
            "Взвешенный ridge по фактическим разностям терминальных исходов; решения из текущего обычного снимка и двух прежних шкал; сравнение с однократным обучением и удалением явных признаков ремонта.",
            "fit.py, autonomous.py по стадиям README, verify_model.py model и проверка публичных вызовов по банкам.",
            "Подбор порога только на 103; отдельная оценка на 114–117, условная передача на 101–102."))
    records.append(dict(id="hypothesis-service-duration-v1",kind="hypothesis",text="Возврат от раннего движения к F обратно к W9 в разных действительных состояниях приносит разные терминальные последствия; длительность полезного вмешательства зависит от достижимости последующего ремонта.",
        refs=[source["id"],er["id"],ck["id"]],files=["plan.md","mechanism.json"],
        details=dict(status="new",parents=[],assumptions=["Фиксированный ранжировщик однозначно определяет направление из обычного снимка."],
            scope="Первые срочные развилки до первой F при периоде износа 2.",
            predictions=["На некоторых геометриях одинаковое время первой F при разной длительности вмешательства даёт разные возможности достигнуть следующего R и B."],
            falsifiers=["На достаточно богатом изолированном наборе все способы окончания управления имеют одинаковые статусы финиша или наблюдаемое улучшение исчезает при автономном развёртывании."],
            support=[],against=[],alternatives=["Для большей части карт направление первого хода полностью определяет итог или штатная W9 лучше выбирает порядок посещений."],
            verification=[],uncertainty="При малом числе различающихся исходов невозможно надёжно отделить влияние ресурсов от скрытой топологии.",change="Исходная версия была сформулирована до первого физического финиша.",
            next=["Учитывать зависимость между первой F и последующим R при обсуждении независимой проверки."])))
    for rec in records:
        for k in rec["files"]:
            if k!="publication.json":shutil.copy2(src/k,work/k)
    write(work/"submission.json",dict(summary=summary,records=records,next=["Директору переданы зарегистрированные полные сравнения и решение о допуске."]))
    print(summary,flush=True)
if __name__=="__main__":main()
