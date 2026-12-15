"""Prepare the immutable Lab JSON and attach full reproducible material within the Lab payload budget."""
import json
import shutil
from seq_banks import HERE,RUN,put,sha
def read(n):return json.loads((HERE/n).read_bytes())
def main():
    held=[read(s+"-physical.json") for s in ("hold-1","hold-2")];both=read("both-physical.json");fit=read("fit.json");idx=read("artifact-index.json")["files"]
    wins=lambda k:" и ".join(str(x["arms"][k]["outcomes"].get("SUCCESS",0)) for x in held)
    pair=both["paired"]["contact -> long"]
    summary=(f"Длинная модель достигла финиша на {wins('long')} картах из 100, короткая — {wins('short')}, W9 — {wins('W9')}, "
             f"прежняя контактная — {wins('contact')}. К прежней модели длинная получила +{len(pair['gain'])}/−{len(pair['loss'])} на 200 картах. "
             f"Повторены все {both['steps']} физических ходов семи политик независимым расчётом.")
    src="physical-service-sequence";mdl="matched-sequence-horizons";exp="second-service-transfer"
    files=["artifact-index.json","geometry-banks.zip","bank-registration.json","training-extension.json","seed-replay.json","implementation.zip","reproduce.json"]
    source=dict(id=src,kind="source",text=f"Физические шаги всех допустимых первых действий при общем продолжении W9. В fit {fit['fit']['actions']} ветвей на {fit['fit']['n']} геометриях, дополнительно 200 внутренних геометрий.",
        refs=[],files=files,details=dict(source_type="physical sibling continuations",family="actual opposite service",locator=str(RUN/"service-sequence/second-contact/all-sibling-trips.zip"),sha256=idx["all-sibling-trips.zip"]["sha256"]))
    model=dict(id=mdl,kind="experiment",text="Короткий и длинный горизонты обучены на одних физических состояниях при равных параметрах и seed. Маска скрывает у короткого горизонта состояние и исход после первого сервиса.",
        refs=[src],files=["selection-plan.json","selection-plan-v2.json","selection-plan-final.json","fit.json","freeze.json","seal.json","short-seal.json","frozen.pt","short.pt",
                          "validation-forecasts.json","mask-invariance.json","costs.json"],details=dict(state="executed",method="Два одинаковых ансамбля, сопоставленное обучение и общий физический подбор.",
                            reproduce="seq_fit.py; seq_trials.py pick; seq_trials.py freeze; seq_forecasts.py",scope="Только зарегистрированные обучающий, внутренний и выборочный разделы."))
    result=dict(id=exp,kind="experiment",text=summary,refs=[src,mdl],files=["report.md","both-physical.json","hold-1-complete-trips.zip","hold-2-complete-trips.zip",
        "hold-1-official-replay.json","hold-2-official-replay.json","hold-1-conditional-forecasts.json","hold-2-conditional-forecasts.json","first-divergence-forecasts.json"],
        details=dict(state="executed",method="Семь политик, отдельная физическая поездка от A до терминала для каждой. Второй расчёт всех ресурсов и повтор установленной модели.",
                     reproduce="seq_trials.py hold-1 and hold-2; seq_results.py; seq_held_predictions.py hold-1 hold-2; seq_verify.py hold-1 hold-2",scope="Две зарегистрированные свежие сотни 891136801/802."))
    records=[source,model,result];required={name for r in records for name in r["files"]};size=lambda n:((HERE/n).stat().st_size+2)//3*4
    assert all((HERE/n).stat().st_size<=2000000 for n in required);total=sum(map(size,required));assert total<=8000000,total
    for name in ("all-sibling-trips.zip","official-training-replay.json","single-intervention-headroom.json","archive-fit-audit.json","archive-val-audit.json","fresh-fit-audit.json","fresh-val-audit.json",
                 "extended-fit-audit.json","counterexamples.json"):
        if (HERE/name).stat().st_size<=2000000 and total+size(name)<=8000000:
            (source if "audit" in name or "training" in name or "sibling" in name else result)["files"].append(name);required.add(name);total+=size(name)
    put(HERE/"submission.json",dict(summary=summary,records=records,next=["Решение о дальнейшем переносе основывать на независимых физических поездках, сохраняя исходные веса."]))
    dest=HERE.parent/"work/second-contact/attempt-1";dest.mkdir(parents=True,exist_ok=True)
    for n in required|{"submission.json"}:
        if not (dest/n).exists():shutil.copyfile(HERE/n,dest/n)
        assert sha(dest/n)==sha(HERE/n)
    print("assembled",len(required),total,flush=True)
if __name__=="__main__":main()
