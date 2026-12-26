from pathlib import Path
import importlib,json,shutil
from zipfile import ZipFile
from common import HERE,RUN,restore,read,write,sha
def main():
    release=HERE/"release";dest=RUN/"local-analogues/local-fuel"
    work=HERE.parent/"work/local-fuel/attempt-1";work.mkdir(parents=True,exist_ok=True)
    m=read(release/"manifest.json")
    for k,h in m["files"].items():assert sha(release/k)==sha(dest/k)==h,k
    for k in ("manifest.json","complete.zip","index.bin"):assert sha(release/k)==sha(dest/k)
    for root in (release,dest):
        for k in ("complete.zip","inputs.zip","raw.zip"):
            with ZipFile(root/k) as z:assert z.testzip() is None
    mod=importlib.import_module("results.RL90-2steps.local-analogues.local-fuel.controller")
    assert Path(mod.__file__).resolve()==(dest/"controller.py").resolve()
    check=read(dest/"validation.json")["methods"]["full"]["changed"][0]
    stage="bank-"+check["name"].split("-")[1][-3:]
    with ZipFile(dest/"raw.zip") as z:
        entry=json.loads(z.read(f"prefixes-{stage}/"+check["name"]+".json"))
    ev=next(item for item in entry["events"] if item["step"]==check["step"])
    model=mod.load();scores=model.scores(restore(ev["view"]),tuple(ev["old"]));assert len(scores)==8 and scores.argmax()==check["alternative"]
    write(work/"publication.json",dict(lab=str(release),diplom=str(dest),mirror_files=len(m["files"])+3,
        complete=sha(dest/"complete.zip"),raw=sha(dest/"raw.zip"),inputs=sha(dest/"inputs.zip"),index=sha(dest/"index.bin"),
        crc="Все три архива проверены в каждой копии",deployed=str(mod.__file__),checked_event=check))
    summary=("На 649 срочных развилках 166 новых геометрий 7×7 верно выбрала направление 636 раз, W9 — 598. "
        "На первых расхождениях относительно W9 исправлено 35 геометрий, испорчено 0. Однако Brier 7×7 хуже 3×3 на 0,002942, внутренний критерий не пройден. "
        "На 24 заранее выбранных независимых картах W9 финишировала 22 раза; чистая грамматика, 3×3, 7×7 — по 21. "
        "В 12 первых расхождениях 3×3 с чистой грамматикой по направлению: четыре исправления и три потери.")
    source=dict(id="source-local-fuel-v1",kind="source",text="Две копии исходного кода, индекса, карт и измерений. Бинарный индекс из 876194 центров воспроизводится побитово по архивным учебным строкам.",
        refs=[],files=["publication.json","manifest.json","core-freeze.json","plan.md","choice.json","banks.json"],
        details=dict(source_type="local_artifact",family="diplom-local-real-maze-analogues",locator=str(dest/"complete.zip"),sha256=sha(dest/"complete.zip"),
        scope="Реальные локальные фрагменты 4000 учебных геометрий, девять раздельных геометрических банков, только 104–109 использованы для измерений."))
    def experiment(name,text,files,method,reproduce,scope):
        return dict(id=name,kind="experiment",text=text,files=files,refs=[source["id"]],details=dict(state="executed",method=method,reproduce=reproduce,scope=scope))
    records=[source,
      experiment("experiment-local-retrieval-v1","Сверены метки 4109 реальных центров и 40 запросов по независимой скалярной реализации. Все 640 тестов симметрий и 10 замен скрытой клетки при том же наблюдении прошли.",
        ["pilot-build.json","index-build.json","retrieval-checks.json"],"Построение и сравнение D4-ближайших учебных центров, проверка по физическим датчикам и отдельной вычислительной реализации.",
        "Выполнить rebuild.py, затем check_retrieval.py в рабочей копии с исходниками и распакованными записями raw.zip.","800 карт пилота; индекс по spatial/large[6000:10000]."),
      experiment("experiment-local-validation-v1",summary,
        ["selection.json","validation.json","local-explanations.json","common-directions.json"],
        "Замороженный выбор из трёх порогов на 104/105. Раздельные внутренние 106–109. Сопоставление с W9, чистой грамматикой и абляциями на тех же наблюдениях.",
        "Из чистой копии запустить observe.py и measure.py на 104/105, metrics_io.py select; далее 106–109, metrics_io.py validate, explain.py и common_choices.py directions.",
        "400 новых карт с родными запасами, без изменения контроллера после выбора порога."),
      experiment("experiment-local-finishes-v1","W9 финишировала 22/24, каждая из четырёх альтернатив 21/24. В основной паре не было спасённых поездок и одна успешная стала неуспешной.",
        ["paired-finishes.json","common-finishes.json","physical-audit.json"],"Из A до реального терминала с одним изменением в выбранный момент. Три дополнительных разных хода для общей таблицы также доведены до конца. Повторены все 32076 действий основной пары.",
        "Выполнить physical.py single, common_choices.py и verify_physical.py. Альтернатива занимает тот же момент на префиксе W9 и тот же штатный снимок.",
        "24 первых по геометрическому SHA среди 36 расхождений, отдельная работа с одноразовым вмешательством. Автономные 101/102 не запускались вследствие зарегистрированного критерия.")]
    for r in records:
        for k in r["files"]:
            if k!="publication.json":shutil.copy2(release/k,work/k)
    write(work/"submission.json",dict(summary=summary,records=records,next=["Передать директору отрицательную проверку локального дополнения и истинные финиши для всех пяти методов."]))
    print(summary,flush=True)
if __name__=="__main__":main()
