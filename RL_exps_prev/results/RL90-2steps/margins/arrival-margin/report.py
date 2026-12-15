from collections import Counter
from math import comb
import json
from banks import HERE


def read(name):return json.loads((HERE/name).read_bytes())


def main():
    run=read("results.json");winner=run["winner"];rows=run["splits"]
    margins=read("prediction-results.json")["scopes"]
    training=read("fit-report.json");cal=read("calibration-report.json");labels=read("label-replay.json")
    delay=read("delay-results.json");out=[]
    def say(*lines):out.extend(lines)
    say("# Что изменил прогноз запаса на конкретной станции","")
    def totals(key,ctrl):
        return rows[key]["arms"][ctrl]["outcomes"]["SUCCESS"]
    say(f"На первой отложенной сотне замороженный контроллер завершил {totals('hold-1',winner)} поездок, "
        f"fuel-strict — {totals('hold-1','fuel-strict')}, wave4 — {totals('hold-1','wave4')}. "
        f"На второй сотне получено соответственно {totals('hold-2',winner)}, {totals('hold-2','fuel-strict')} и "
        f"{totals('hold-2','wave4')}. Конфигурация `{winner}` выбрана по завершённым поездкам отдельной учебной сотни.","",
        "| Набор | Wave4 | Fuel-strict | Кандидат | Новые / потерянные против wave4 | Новые / потерянные против fuel-strict |",
        "|---|---:|---:|---:|---:|---:|")
    for k,title in (("pick","Отбор"),("hold-1","Первая отложенная"),("hold-2","Вторая отложенная")):
        def counts(a):
            v=rows[k]["paired"][a]["pairs"];return f"{v.get('gain',0)} / {v.get('loss',0)}"
        say(f"| {title} | {totals(k,'wave4')} | {totals(k,'fuel-strict')} | {totals(k,winner)} | {counts('wave4')} | {counts('fuel-strict')} |")
    scores=read("freeze.json")["ranking"]
    normal=[v["wins"] for k,v in scores.items() if not k.startswith("calibrated")]
    extra=[v["wins"] for k,v in scores.items() if k.startswith("calibrated")]
    say("",f"На сотне отбора варианты основной сети получили от {min(normal)} до {max(normal)} финишей, "
        f"варианты с дополнительной калибровкой — от {min(extra)} до {max(extra)}. "
        f"В замороженной политике используется {'основная сеть с дополнительной калибровкой' if winner.startswith('calibrated') else 'основная сеть'}.")
    holds=[rows[k] for k in ("hold-1","hold-2")]
    for reference in ("wave4","fuel-strict"):
        pairs=sum((Counter(r["paired"][reference]["pairs"]) for r in holds),Counter())
        g,l=pairs["gain"],pairs["loss"];n=g+l
        p=min(1.,2*sum(comb(n,i) for i in range(min(g,l)+1))/2**n) if n else 1.
        say("",f"На двух отложенных сотнях против {reference} число выигранных пар равно {g}, потерянных — {l}. "
            f"Двусторонний точный знаковый тест пар даёт p = {p:.3f}.")
    say("","## Расход ресурса в момент первого расхождения","",
        "В каждой строке обе политики находились в одной и той же клетке после одинаковой последовательности действий. "
        "Учитель сравнил назначения, через которые можно завершить маршрут после старого и нового хода. "
        "Точки назначения включают две F, две R и выход. Для расхода после первого контакта посчитаны только станции.","",
        "| Сравнение на 200 картах | Первый различный ход | Больше / меньше выполнимых назначений | Больше / меньше назначений с 4 лишними ходами до станции | Больше / меньше станций с 4 лишними ходами после | Короче / длиннее лучший полный маршрут |",
        "|---|---:|---:|---:|---:|---:|")
    for reference in ("wave4","fuel-strict"):
        corr=[r["paired"][reference] for r in holds]
        def different(key):
            count=sum((Counter(v["margin_changes"][key]) for v in corr),Counter())
            return f"{count['better']} / {count['worse']}"
        say(f"| {reference} | {sum(v['changes'] for v in corr)} | {different('feasible_sites')} | {different('pre4')} | {different('post4')} | {different('shortest')} |")
    second=sum((Counter(r["paired"]["fuel-strict"]["margin_changes"]["viable_second_moves"]) for r in holds),Counter())
    say("",f"После смены первого различного действия относительно fuel-strict число допустимых следующих направлений, "
        f"из которых ещё можно закончить поездку, выросло на {second['better']} картах и сократилось на {second['worse']}. "
        f"На {second['same']} картах число таких продолжений совпало. Немедленный выход в B учитывается отдельно.")
    cases=[e for r in holds for e in r["divergences"] if e["reference"]=="fuel-strict" and e["pair"] in ("gain","loss")]
    if cases:
        say("","| Карта | Изменение | Номер иного хода, от 0 | Первый сервис до → после | Выполнимые назначения | Длина лучшего пути до → после |",
            "|---|---|---:|---|---:|---:|")
        for item in cases:
            say(f"| {item['name']} | {item['reference_result']} → {item['candidate_result']} | {item['index']} | "
                f"{item['reference_first']} → {item['candidate_first']} | {item['old']['feasible_sites']} → {item['new']['feasible_sites']} | "
                f"{item['old']['shortest'] if item['old']['shortest'] is not None else '∞'} → "
                f"{item['new']['shortest'] if item['new']['shortest'] is not None else '∞'} |")
    say("","При первом фактическом входе учитель вычислил минимальный запас другого ресурса для данной станции и чётности. "
        "Для F это единицы исправности, для R — единицы топлива. Ниже приведено число входов в станцию и число состояний, "
        "в которых робот ещё мог физически закончить сразу либо после расхода в месте обслуживания.","",
        "| Политика | Первых F / R | Выполнимо сразу | Выполнимо после 2 ходов | Выполнимо после 4 ходов |",
        "|---|---:|---:|---:|---:|")
    for a in ("wave4","fuel-strict",winner):
        reached=[k for r in holds for k in r["arrivals"] if k["arm"]==a]
        f=sum(k["site"].startswith("F") for k in reached)
        n=[sum(k["post_debit_feasible"][t] for k in reached) for t in range(3)]
        say(f"| {a} | {f} / {len(reached)-f} | {n[0]} | {n[1]} | {n[2]} |")
    say("","## Устойчивость в полных физических поездках","",
        "На отдельной учебной сотне к целевому моменту добавлялись реальные удары в видимую стену. "
        "В таблице все 100 стартов. Если робот не добрался до станции или не имел неподвижного действия, "
        "в его поездке расход пропускался. В последнем столбце показаны случаи, когда сам расход сделал финиш физически невозможным.","",
        "| Политика | Момент и число ходов | Финиши | Новые / потерянные против 0 | Вмешательств | Возможность финиша потеряна по учителю |",
        "|---|---|---:|---:|---:|---:|")
    for a in ("fuel-strict","candidate"):
        for tag,label in (("zero","Штатно"),("pre2","На старте, 2"),("pre4","На старте, 4"),("post2","После первой станции, 2"),("post4","После первой станции, 4")):
            k=delay["table"][a+"/"+tag]
            say(f"| {winner if a=='candidate' else a} | {label} | {k['success']} | {k['gain_vs_zero']} / {k['loss_vs_zero']} | {k.get('applied',0)} | {k.get('can_finish_to_impossible',0)} |")
    pooled=sum((Counter(v["specific_site"]) for v in margins.values()),Counter())
    difficult=sum((Counter(v["feasible_action_disagreements"]) for v in margins.values()),Counter())
    say("","## Что распознаёт наблюдение","",
        f"На двух отложенных банках проверено {sum(v['active_states'] for v in margins.values())} активных состояний на фактических маршрутах кандидата. "
        f"Когда была выполнима ровно одна из четырёх первых станций, наибольший прогноз указал её "
        f"в {pooled['exact_on_single']} из {pooled['one_feasible_site']} состояний. "
        f"В {difficult['states']} состояниях одни разрешённые ходы сохраняли финиш, а другие его исключали. "
        f"Кандидат сохранил возможность в {difficult['candidate_action_feasible']} случаях, исходный ход fuel-strict в тех же состояниях — "
        f"в {difficult['fuel_strict_action_feasible']}. Соседние наблюдения внутри одной поездки зависимы. "
        "Число независимых стартов в этом сравнении равно 200.","",
        "| Вопрос для хода и станции | Чувствительность | Специфичность |",
        "|---|---:|---:|")
    for k,title in (("feasible","Достижим финиш"),("pre2","Выдержит 2 хода до"),("pre4","Выдержит 4 хода до"),("post2","Выдержит 2 хода после"),("post4","Выдержит 4 хода после")):
        c=sum((Counter({f:v["thresholds"][k][f] for f in ("tp","tn","fp","fn")}) for v in margins.values()),Counter())
        say(f"| {title} | {c['tp']/max(1,c['tp']+c['fn']):.1%} | {c['tn']/max(1,c['tn']+c['fp']):.1%} |")
    proof=sum((Counter(v["optimistic_filter"]) for v in margins.values()),Counter())
    say("",f"Геометрические и ресурсные нижние границы исключили {proof['excluded']} из {proof['checked_site_actions']} "
        f"проверенных пар хода и назначения. В числе исключённых учитель нашёл {proof['true_viable_exclusions']} "
        "физически выполнимых вариантов на этих траекториях.")
    def grouped(n):return f"{n:,}".replace(","," ")
    say("",f"Число независимых сверок запаса составило {grouped(training['teacher_independent_checks'])}, длины завершения — "
        f"{grouped(cal['reference_shortest_action_checks'])}. При повторной разметке из окончательных DLL "
        f"совпали входы, маски и метки во всех {labels['compared']} состояниях. "
        f"Число независимо воспроизведённых действий в основных банках составило {grouped(sum(r['actions'] for r in rows.values()))}, "
        f"в опыте с расходом ресурса — {grouped(delay['actions'])}. На двух штатных отложенных сотнях все восемь оценок "
        f"совпали в {grouped(sum(r['after_service_equality'] for r in holds))} решениях после первого обслуживания.","",
        "[Все карты и парные расхождения](results.json) · [Действия всех физических вариантов](physical-episodes.zip) · "
        "[Пороговые ошибки оценок](prediction-results.json) · [Веса и правила применения](freeze.json)")
    raw=("\n".join(out)+"\n").encode()
    target=HERE/"outcomes.md"
    if not target.exists() or target.read_bytes()!=raw:target.write_bytes(raw)


if __name__=="__main__":main()
