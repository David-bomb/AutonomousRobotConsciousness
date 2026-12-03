"""Stage capped immutable attachments and reference the full published archives by hash."""
import json
import shutil
from station_banks import HERE,RUN,sha,put

def load(n):return json.loads((HERE/n).read_bytes())

def main():
    tr=load("training-report.json");z=load("combined-summary.json");index=load("artifact-index.json")
    holds=[load(s+"-summary.json") for s in ("hold-1","hold-2")]
    win=lambda obj,k:obj["arms"][k]["outcomes"].get("SUCCESS",0)
    p=z["paired"]["wave9 -> specific"]
    summary=(f"Штатная специальная политика закончила {win(holds[0],'specific')}/100 и {win(holds[1],'specific')}/100; "
        f"волна 9 — {win(holds[0],'wave9')} и {win(holds[1],'wave9')}, обычная ближайшая — {win(holds[0],'nearest')} и {win(holds[1],'nearest')}. "
        f"Относительно волны 9 за две сотни приобретено {len(p['gain'])}, потеряно {len(p['loss'])}. Заезды и знаки проверены независимым воспроизведением.")
    pub=RUN/"witness/specific-stations"
    def entry(id,kind,txt,refs,files,details):return dict(id=id,kind=kind,text=txt,refs=refs,files=files,details=details)
    source_id="witness-concrete-training-and-banks";model_id="witness-joint-and-nearest";physical_id="witness-held-paired-outcomes"
    archives={e["file"]:e for e in index["archives"]}
    r0=entry(source_id,"source",f"Две независимые физические траектории на каждой из {tr['fit_maps']} карт обучения и {tr['validation_maps']} карт валидации из spatial/large. Полное распределение кандидатов, карты и манифесты сохранены. Закрытые сотни сгенерированы заранее по двум независимым seed.",
      [],["bank-registration.json","source-provenance.json","training-report.json","fresh-banks.zip","artifact-index.json","implementation.zip","training-routes.json.gz"],
      dict(source_type="geometry_and_supervision",family="specific-station-identity",locator=str(pub/"supervision-samples.zip"),sha256=archives["supervision-samples.zip"]["sha256"]))
    m=z["learned_metrics"]
    r1=entry(model_id,"experiment",f"Две сравнимые сети получили один и тот же набор физических состояний и разбиение. Для конкретной сети на 200 новых стартах точны пара и исходный порядок {m['initial.exact_pair_order'][0]}/{m['initial.exact_pair_order'][1]}. Отдельно проверены движение к неближайшей F и R, совместимые пары и расхождения знаков.",
      [source_id],["pick-design.json","forced-F-design.json","freeze.json","specific-fit.json","nearest-fit.json","frozen.pt","nearest-frozen.pt","seal.json","nearest-control-seal.json","report.md"],
      dict(state="executed",method="Одинаковый seed и объём обучения для двух семейств, исходный тип и общая физика в обоих. В специальном семействе дополнительные лоссы на множество пар, четыре конкретных направления и целевую смесь. Выбор по отдельной сотне до held.",
           reproduce="python -B fit_stations.py; python -B station_trials.py register pick freeze",scope="Отдельные исходные учебные геометрии и свежий pick из 100 стартов."))
    r2=entry(physical_id,"experiment",summary,[source_id,model_id],
      ["hold-1-raw.zip","hold-2-raw.zip","hold-1-diagnostics-raw.zip","hold-2-diagnostics-raw.zip","combined-summary.json","counterexamples.json","package-check.json"],
      dict(state="executed",method="Обычные полные поездки из начального состояния, новый контроллер в каждой поездке, изолированные контролируемые замены. По именам сохранены все приобретения и потери, реальные контакты и сравнение R-first. Физически повторены все действия независимым расчётом и отдельно запущен опубликованный вход.",
           reproduce="python -B station_trials.py hold-1 hold-2; python -B witness_diagnostics.py hold-1 hold-2 summarize; python -B verify_witness.py",scope="Две отдельные сотни seed 691128701/702. Режимы oracle указаны отдельно."))
    obj=dict(summary=summary,records=[r0,r1,r2],next=["Оценивать пригодность программы по парным исходам обеих новых сотен и целевой слепой проверке директора."])
    put(HERE/"submission.json",obj)
    work=HERE.parent/"work/specific-stations/attempt-1";work.mkdir(parents=True,exist_ok=True)
    names={n for r in obj["records"] for n in r["files"]}|{"submission.json"}
    size=sum(((HERE/n).stat().st_size+2)//3*4 for n in names if n!="submission.json")
    assert size<=8000000 and all((HERE/n).stat().st_size<=2000000 for n in names),(size,{n:(HERE/n).stat().st_size for n in names})
    for n in names:
        dst=work/n
        if not dst.exists():shutil.copyfile(HERE/n,dst)
        assert sha(dst)==sha(HERE/n)
    print(summary,"attachments bytes encoded",size)

if __name__=="__main__":main()
