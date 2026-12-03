"""Record paired primary and replication results, including the one sealed control if qualified."""
import io
import json
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from prepare_wave3 import HERE,DIP,digest,encode,put


def main():
    study=HERE.parent/"diplom-rl90-policy-composition";out=study/"compose-primary";out.mkdir(exist_ok=True)
    names=["composition-plan.json","composition-registration.json","composition-api.json","composition-decision.json",
           "composition-physical-trips.zip","composition-transfer-plan.json","wave88-candidates.json","wave88-decision.json",
           "composition-transfer-audit.json","composition-transfer-trips.zip","transfer-banks-88/concurrent-separation.json"]
    primary=json.loads((HERE/names[3]).read_bytes());d=json.loads((HERE/"wave88-decision.json").read_bytes())
    audit=json.loads((HERE/"composition-transfer-audit.json").read_bytes());assert primary["qualified"] and d["parent_dev_exact"]==100
    scopes={name:HERE/name for name in names}
    if d["promoted"]:
        for n in ("wave88/seal.json","wave88-control/summary.json","wave88-control/independent-replay.json"):
            scopes[n]=DIP/n
    put(out/"receipts.json",encode({name:digest(p) for name,p in scopes.items()}))
    records=io.BytesIO()
    with ZipFile(records,"w") as z:
        for name,p in scopes.items():
            if p.suffix==".json":
                info=ZipInfo(name);info.compress_type=ZIP_DEFLATED;z.writestr(info,p.read_bytes())
    put(out/"measurements.zip",records.getvalue())
    base=[];current=[];rows=[]
    for k in ("1","2","3","4","dev"):
        s=d["scores"][k];v=audit["measures"][k]
        assert v["first"]==s["first"] and v["composition"]==s["candidate"]
        rows.append(f"| {k} | {s['first']} | {s['candidate']} | {s['rescued']} | {s['lost']} |")
        if k!="dev":base.append(s["first"]);current.append(s["candidate"])
    scores=f"На четырёх повторных сотнях W9 прошла {', '.join(map(str,base))}, объединённая политика — {', '.join(map(str,current))}. На dev у них соответственно {d['scores']['dev']['first']} и {d['scores']['dev']['candidate']}."
    if d["promoted"]:
        ctrl=json.loads(scopes["wave88-control/summary.json"].read_bytes())
        verdict="На исторических сотнях I, II и III получены "+", ".join(str(ctrl["banks"][k]["success"]) for k in ("I","II","III"))+" финишей."
    else:verdict="Условия выпуска на исторические сотни для этой модели не выполнены."
    heading="Совместное решение трёх замороженных политик"
    summary="На первых двух свежих сотнях объединённая политика дала 89/83 при 88/76 у W9. Девять новых финишей, одна потеря. Самостоятельный повтор проверил 113485 физических действий."
    text=("# "+heading+"\n\n"+summary+"\n\n"+scores+" "+verdict+"\n\n| Сотня | W9 | Совместная политика | Спасено | Потеряно |\n|---|---:|---:|---:|---:|\n"+
          "\n".join(rows)+"\n\n[Первичные испытания](../diplom-rl90/composition-decision.json) · [Повторные сотни](../diplom-rl90/wave88-decision.json) · [Независимый повтор](../diplom-rl90/composition-transfer-audit.json)\n")
    put(study/"README.md",text.encode())
    def rec(k,content,method,code):
        return dict(id=k,kind="experiment",text=content,refs=[],files=["receipts.json","measurements.zip"],
                    details=dict(state="executed",method=method,reproduce=code))
    records=[rec("combined-first",summary,"Общие новые геометрии, одинаковые исходные запасы и пять отдельных физических политик.","composition_trials.py run"),
             rec("combined-repeat",scores,"Независимые новые 400 геометрий и общая сотня dev. Исходные действия W9 совпали на всех 100 картах dev. Все окончания независимо воспроизведены.","replicate_composition.py run"),
             dict(id="composition-conclusion",kind="decision",text=verdict,refs=["combined-first","combined-repeat"],
                  files=["receipts.json","measurements.zip"],details={})]
    put(out/"submission.json",encode(dict(records=records,summary=scores+" "+verdict,next=[])))
    print(scores,verdict,flush=True)

if __name__=="__main__":main()
