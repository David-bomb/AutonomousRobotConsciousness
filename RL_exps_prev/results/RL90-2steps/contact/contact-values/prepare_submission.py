"""Freeze the lab submission and preserve larger raw corpora through identified external archives."""
import json
import shutil
from contact_banks import HERE,RUN,sha,put
def read(n):return json.loads((HERE/n).read_bytes())
def record(i,k,t,refs,files,details):return dict(id=i,kind=k,text=t,refs=refs,files=files,details=details)
def main():
    fit=read("fit-report.json");result=read("combined-physical.json");audit=read("archived-branch-audit.json");pr=read("validation-forecasts.json")
    hold=[read("hold-"+str(i)+"-physical.json") for i in (1,2)]
    w=lambda s,k:s["arms"][k]["outcomes"].get("SUCCESS",0);pair=result["paired"]["wave9 -> contact"]
    summary=(f"Модель фактического контакта дала {w(hold[0],'contact')}/100 и {w(hold[1],'contact')}/100, W9 — {w(hold[0],'wave9')} и {w(hold[1],'wave9')}, "
             f"согласованный градиентный контроль — {w(hold[0],'gradient')} и {w(hold[1],'gradient')}. К W9 по 200 картам +{len(pair['gain'])}/−{len(pair['loss'])}. "
             f"Проверены {result['physical_actions_independently_replayed']} физических шагов отложенных заездов.")
    src="contact-physical-siblings";obj="contact-action-multitask";ph="contact-frozen-transfer";pub=RUN/"contact/contact-values"
    idx=read("artifact-index.json");arc=idx["archives"]["sibling-contact-trips.zip"]
    a=record(src,"source",f"На {fit['archived']['maps']+fit['additional']['maps']} независимых картах обучения собраны фактические контакты при одинаковом W9 после всех допустимых первых действий выбранных ранних развилок. В 600 архивных картах доступны полные исходы. Реальная длина и запас отделены от кратчайшего оракульного пути.",
        [],["bank-registration.json","exclusion-audit.json","source-provenance.json","artifact-index.json","implementation.zip","archived-branch-audit.json","fit-branch-audit.json",
            "validation-branch-audit.json","archived-endpoint-comparison.json","archived-contact-mechanisms.json","identical-contact-followups.json","official-training-replay.json","handoff-provenance.json"],
        dict(source_type="physical_counterfactual_actions_and_geometry_manifest",family="first-real-contact",locator=str(pub/"sibling-contact-trips.zip"),sha256=arc["sha256"]))
    b=record(obj,"experiment",f"На независимых штатных ранних состояниях проверены тип и адрес первого контакта, время и запас второго ресурса. На {pr['summary']['n']} легальных действиях точность исхода первого контакта равна {100*pr['summary']['first_outcome_accuracy']:.2f}%. Параллельный градиентный контроль использовал те же исходные признаки и разбиение.",
        [src],["fit-report.json","pick-plan.json","pick-plan-original.json","pick-plan-separated-trips.json","freeze.json","frozen.pt","gradient-frozen.pt","seal.json","gradient-control-seal.json","validation-forecasts.json","label-volume-design.json","matched-scale-comparison.json"],
        dict(state="executed",method="Две независимо инициализированные публичные модели фактического контакта и отдельная модель истинного знака градиента. Отбор по собственной новой сотне после внутренней геометрической валидации.",
             reproduce="python -B fit_contact.py; python -B contact_trials.py register pick freeze; python -B contact_assess.py forecasts",scope="Обучение и отбор исключают 200 геометрий конечной проверки."))
    c=record(ph,"experiment",summary,[src,obj],["report.md","hold-1-physical-trips.zip","hold-2-physical-trips.zip","combined-physical.json","counterexamples.json","package-check.json","held-conditional-accuracy.json","held-first-overrides.json","hold-1-primary-replay.json","hold-2-primary-replay.json"],
        dict(state="executed",method="Один отдельный полный физический заезд на контроллер и карту. Разбор изменения типа, адреса, времени фактического первого контакта и результата. Второй расчёт стен и ресурсов по полным журналам, повтор реального опубликованного входа и исходного генератора.",
             reproduce="python -B contact_trials.py hold-1 hold-2; python -B contact_assess.py totals; python -B verify_contact.py installed",scope="Две независимые сбалансированные сотни 891131701 и 891131702."))
    obj=dict(summary=summary,records=[a,b,c],next=["Решение о дальнейшем переносе принимать по парным потерям и приобретениям за обе сотни."])
    work=HERE.parent/"work/contact-evidence/attempt-1";work.mkdir(parents=True,exist_ok=True)
    allfiles={n for r in obj["records"] for n in r["files"]}
    encoded=lambda name:((HERE/name).stat().st_size+2)//3*4
    size=sum(encoded(f) for f in allfiles)
    for name in ("sibling-contact-trips.zip","archived-complete-actions.zip","all-study-maps.zip"):
        if (HERE/name).stat().st_size<=2000000 and size+encoded(name)<=8000000:
            a["files"].append(name);allfiles.add(name);size+=encoded(name)
    assert size<=8000000 and all((HERE/n).stat().st_size<=2000000 for n in allfiles),(size,{n:(HERE/n).stat().st_size for n in allfiles})
    put(HERE/"submission.json",obj);allfiles.add("submission.json")
    for n in allfiles:
        dst=work/n
        if not dst.exists():shutil.copyfile(HERE/n,dst)
        assert sha(dst)==sha(HERE/n)
    print("prepared",len(allfiles),size,flush=True)
if __name__=="__main__":main()
