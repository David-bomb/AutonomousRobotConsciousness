"""Preserve the fitted objective comparison and the goal-side survey experiment in the Lab journal."""
import argparse
import io
import json
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def data(path):
    return json.loads((HERE/path).read_bytes())


def finish(family):
    terminal=family=="credit-return"
    study=HERE.parent/("diplom-rl90-terminal-credit" if terminal else "diplom-rl90-frontier-components")
    out=study/("deployed-return" if terminal else "exit-side");out.mkdir(exist_ok=True)
    folder="terminal-confirmation/"+family+"/";selection=data(folder+"selection.json");audit=data(folder+"independent-replay.json")
    assert audit["selection"]==digest(HERE/folder/"selection.json")
    scores=next((SURVEY/"action-search"/family/"fit").glob("scores-80-*.json"))
    fit=json.loads(scores.read_bytes())
    files=[family+"-plan.json",family+"-selection-trips.zip",folder+"selection.json",folder+"independent-replay.json",
           "extra-map-separation-"+family+".json",family+"-hold/concurrent-separation.json"]
    if selection["winner"] is not None:files.append(folder+"decision.json")
    if terminal:
        files.extend(["survey/terminal-credit.json","survey/terminal-credit-original-api.json","terminal-credit.zip","survey/credit-return-fit.json",
                      "survey/credit-return-weights.npz","discount-clock-plan.json","survey/discount-clock.json","discount-clock.zip"])
        evidence=data("survey/terminal-credit.json");clock=data("survey/discount-clock.json")
        assert evidence["credit"]["changed"]==23 and clock["ties"]["failure_measurably_ordered"]==66
        title="Конечная награда при самостоятельном окончании поездки"
        intro="На 1600 учебных картах при одинаковом начале поездки W9 самостоятельно финишировала 1340 раз. После передачи управления учителю при посещении двух типов станций получился 1391 финиш. Из 2025 парных сравнений ранних действий на 14 геометриях изменились 23 результата сравнения. Двадцать четыре окончания отдельно проверены исходной векторной библиотекой."
        more="В 66 парах с двумя провалами и разной длительностью исходное дисконтирование оценило более длинную неудачу выше. Среди 190 пар с разным настоящим исходом лишь на двух геометриях разность дисконтированных оценок стала меньше 0,05. При обучении идентичных голов использованы 1371 геометрия и 229 отдельных геометрий для оценки предсказаний."
        detail="идентичные публичные признаки и архитектура, два разных источника конечного исхода и автономный вариант с повышенным весом спорных состояний"
        commands="terminal_credit.py, audit_credit_api.py, discount_clock.py, fit_credit_return.py"
    else:
        files.extend(["survey/exit-frontier-pilot.json","exit-frontier-pilot.zip","late-reflection-sample.json"])
        title="Ограничение разведки неизвестными областями с выходом или сервисом"
        intro="Робот выделял область, связанную с его положением по уже открытым дорогам. Среди 51 прежнего учебного отказа ограничение разведки изменило ход в 12 поездках при строгом правиле одного входа и в 17 по более широкому правилу. Среди 102 успешных было соответственно 13 и 20. Для 51 снимка принадлежность всех клеток областям проверена отдельным поиском."
        more="На 80 физических картах W9 финишировала 70 раз, постоянный строгий фильтр — 68, постоянный широкий — 67. При периодическом переключении фильтра число отказов по лимиту достигало 12 из 80. Полные действия сохранены, включая поездки с циклическим движением."
        detail="общие настоящие геометрии, три варианта фильтра и четыре публичных условия применения"
        commands="frontier_component_pilot.py, run_policy_series.py exit-frontier"
    rows=["| Конфигурация | Правило | Финиши из 80 | Финиши из 100 при подборе |",
          "|---:|---|---:|---:|"]
    for num in sorted(fit,key=int):
        pick=selection["selection"].get(num)
        rows.append(f"| {num} | {fit[num]['parameters']} | {fit[num]['wins']} | {pick[1] if pick else '—'} |")
    if selection["winner"] is None:
        decision="До новых двух сотен не дошёл ни один из вариантов. Исходная W9 прошла 87 из 100 карт подбора."
    else:
        record=data(folder+"decision.json");b=record["blocks"];assert len(b)==2
        decision=(f"После подбора выбрана конфигурация {selection['winner']} с параметрами {selection['parameters']}. "
                  f"На свежих сотнях она прошла {b[0]['candidate']} и {b[1]['candidate']} лабиринтов, W9 — {b[0]['baseline']} и {b[1]['baseline']}. "
                  f"Суммарно спасено {sum(x['rescued'] for x in b)} и потеряно {sum(x['lost'] for x in b)} прежних финишей. "+
                  ("Достигнут заранее заданный порог допуска к четырём повторным сотням." if record["qualified"] else "Порог допуска к четырём повторным сотням не достигнут."))
    direction="Знак в формуле дисконтированного возврата характеризует стимул принудительно заданных наград и длительности. Для оценки фактического поведения решающим остаётся реальный выход B." if terminal else "Наличие связи с нужной областью даёт геометрическое ограничение. Ещё одной причиной финиша может быть сокращение пути к уже посещённой станции."
    links=f"[Протокол](../diplom-rl90/{family}-plan.json) · [Исходы отбора](../diplom-rl90/{folder}selection.json) · [Независимый физический повтор](../diplom-rl90/{folder}independent-replay.json)"
    put(study/"README.md",("# "+title+"\n\n"+intro+"\n\n"+more+"\n\n"+decision+"\n\n"+"\n".join(rows)+"\n\n"+direction+" "+links+"\n").encode())
    put(out/"receipts.json",encode({n:digest(HERE/n) for n in files}))
    small=io.BytesIO()
    with ZipFile(small,"w") as z:
        for n in files:
            if n.endswith(".json"):
                info=ZipInfo(n);info.compress_type=ZIP_DEFLATED;z.writestr(info,(HERE/n).read_bytes())
    put(out/"measurements.zip",small.getvalue())
    def item(tag,txt,cmd):
        return dict(id=family+"-"+tag,kind="experiment",text=txt,refs=[],files=["receipts.json","measurements.zip"],
                    details=dict(state="executed",method=detail,reproduce=cmd))
    put(out/"submission.json",encode(dict(records=[item("measure",intro,commands),item("fit",more,commands),
                          item("physical",decision,"run_policy_series.py "+family+", audit_selected_trips.py "+family)],
                          summary=decision,next=[])))
    print(decision,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=("credit-return","exit-frontier"));finish(p.parse_args().family)
