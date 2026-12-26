"""Render E71 from the confirmed stages and an independent 100-map native repeat."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
p=Path(__file__).resolve().parent
r=p/"runs"
read=lambda n:json.loads((r/n).read_bytes())
rows=lambda n:[json.loads(s) for s in (r/n).read_bytes().splitlines()]
def dec(x,n=2):return "—" if x is None else f"{x:.{n}f}".replace(".",",").replace("-","−")
def pc(x):return dec(100*x)
def main():
    c=read("comparison.json");sel,sl=c["selected"],c["supervised"];sc=c["scores"];iv=read("independent-result.json")
    true=read("PL01-summary.json");diag=read("PL02d-summary.json");m=read("PL-M-result.json");d=diag["sections"]["all"]
    slscore=sc[sl]["success"];rlscore=sc[sel]["success"];base=sc["PL00-base"]["success"];uniform=sc["PL04-uniform"]["success"]
    truthrows=[]
    for group in ("all","order0","order1","order2"):
        z=true["sections"][group];a,b=z["scores"]["full"],z["scores"]["prior"]
        truthrows.append(f'| {group} | {z["n"]} | {pc(a["hit"])} | {pc(b["hit"])} | {dec(a["nll"],3)} | {dec(b["nll"],3)} | {pc(a["order_hit"])} | {pc(b["order_hit"])} |')
    rawtruth=true["sections"]["all"]["scores"];t=rawtruth["full"];null=rawtruth["prior"];ex=true["counterexamples"][0]
    ctr=next(x for x in m["cases"] if x["F"]==[[4,0],[6,0]] and not x["R"])
    scores=ctr["raw_assignment_masses"];prob_amb=[scores[i][0] for i in range(3)]
    compare=[]
    for mode in ("full","uniform","noB","density"):
        keys=["first_hit","nll_p_first","current_hit","nll_p_current","hit","covered_hit","covered_ess","covered_world_ess","covered_max_world"]
        v=[d[mode+"_"+s]["mean"] for s in keys]
        compare.append(f'| {mode} | {pc(v[0])} | {dec(v[1],3)} | {pc(v[2])} | {dec(v[3],3)} | {pc(v[4])} | {pc(v[5])} | {dec(v[6])} | {dec(v[7])} | {pc(v[8])} |')
    coverage=[]
    for group in ("all","initial","late"):
        z=diag["sections"][group]
        coverage.append(f'| {group} | {z["coverage"]["n"]} | {pc(z["coverage"]["mean"])} | {pc(z["start_possible"]["mean"])} | {pc(z["start_chosen"]["mean"])} | {dec(z["worlds"]["mean"])} | {dec(z["pairs"]["mean"])} | {pc(z["full_covered_fallback"]["mean"])} |')
    native=[]
    for tag,s in sc.items():
        z=s["statuses"];cover="—" if tag=="PL00-base" else pc(s["covered"]/s["steps"])
        zero="—" if tag=="PL00-base" else pc(s["zero_evidence"]/s["steps"])
        native.append(f'| {tag} | {s["success"]} | {z.get("EMPTY",0)} | {z.get("BROKEN",0)} | {z.get("LIMIT",0)} | {cover} | {zero} |')
    pairs=[f'| {v["test"]} к {v["control"]} | {len(v["gains"])} | {len(v["losses"])} | {len(v["changed_first"])} | {len(v["changed_commands"])} |' for v in c["paired"]]
    selected={x["name"]:x for x in rows(sel+"-dev.jsonl")};control={x["name"]:x for x in rows("PL04-uniform-dev.jsonl")}
    u=next(v for v in c["paired"] if v["control"]=="PL04-uniform");gains=[]
    for n in u["gains"]+u["losses"]:
        b,x=control[n],selected[n];first=next((i+1 for i,(l,k) in enumerate(zip(b["moves"],x["moves"])) if k!=l),"—")
        gains.append(f'| {n} | {b["status"]}, {b["steps"]} | {x["status"]}, {x["steps"]} | {first} |')
    changed=("Карты с изменившимся финишем при переходе от uniform к full.\n\n| Карта | Uniform, исход и шаги | Full, исход и шаги | Первое расхождение |\n|---|---|---|---:|\n"+"\n".join(gains)
        if gains else "При переключении uniform/full факт финиша совпал на всех ста картах.")
    families=[]
    for f,b in sc["PL00-base"]["families"].items():
        z=diag["sections"][f]
        families.append(f'| {f} | {b} | {sc[sl]["families"][f]} | {sc[sel]["families"][f]} | {sc["PL04-uniform"]["families"][f]} | {pc(z["coverage"]["mean"])} |')
    p0=rows("PL03p-updates.jsonl")[0];train=c["train"];key=read("PL03-selected.json")["sha256"]
    a=d["full_hit"]["mean"]-d["uniform_hit"]["mean"];b=d["full_first_hit"]["mean"]-d["uniform_first_hit"]["mean"]
    fit=sum(z["snapshots"] for z in rows("PL02d-shards.jsonl") if z["group"]=="fit")
    bounds=m["square"];counters=read("PL02d-counterexamples.json");local=""
    if counters:
        y=counters[0];local=f'Например, {y["name"]}, шаг {y["step"]}. Full советует {y["modes"]["full"]["move"]}, uniform {y["modes"]["uniform"]["move"]}, множество учительских команд {y["truth_action"]}.'
    text=f"""# E-0071 · Что координаты B, F и R сообщают о скрытой дороге

**При известной настоящей карте и старте вероятность размещения правильно определила первый намеренный адрес в {pc(t["hit"])}% из 480 случаев T01, априор по числу станций — в {pc(null["hit"])}%.** На E18-dev получены {base}/100 у замороженной опоры E56, {sc["PL00-full"]["success"]}/100 при включении нового закона до обучения E71, {slscore}/100 после учителя и {rlscore}/100 после собственного CUDA RL. Контроль с равными весами тех же миров и стартов дал {uniform}/100. [Замороженные веса](runs/frozen.pt) · [Манифест PL05](runs/PL05-handoff.json)

## Что измеряет правдоподобие

Из фиксированных G и A вычисляются ранг B, канонический кратчайший путь генератора, вероятность каждого посева на пути или после одного–пяти случайных шагов и вероятность остальных координат при выборе без возвращения. По подходящим порядкам F/R и адресам суммируются массы. Запрет d<10 применяется после сырого выбора B. Отбор по начальным ресурсам, прохождению B до конца свидетельского пути и последующим пополнениям в этот расчёт не входит. В PL01 ранг B общий для всех назначений на данном G,A и при нормировке сокращается. Поэтому прирост PL01 измеряет информацию о посевах, содержащуюся в конфигурации станций относительно канонического пути. [Первоисточник закона](../E-0018/data/generate.py) · [Аналитическое ядро](placement.cpp)

В искусственном коридоре A=0, B=15, F={{4,6}} три механизма дают один и тот же наблюдаемый набор. Их вклады в вероятность набора условно на B равны {dec(prob_amb[0],6)} для отсутствия посева, {dec(prob_amb[1],6)} для посева в 4, {dec(prob_amb[2],6)} для посева в 6. Первое физическое обслуживание на прямом пути во всех случаях в точке 4. Максимальное расхождение независимого прямого перебора и ядра {m["max_absolute_error"]:.2e}. На квадрате 4×4 сырая масса выбора углового B {dec(bounds["last"]["raw_B"],5)}, длина равна 3, итоговый вес нулевой; общая масса после фильтра длины также нулевая. Для одной слоевой ничьей порядок (x,y) даёт {dec(bounds["tie"]["x_first"],5)}, плоский индекс дал бы {dec(bounds["tie"]["y_first"],5)}. [Исходные вычисления](runs/PL-M-result.json) · [Независимый разбор](evaluation/protocol-review.md)

## Истинные G и A у измерителя на T01

| Число посевов | Карт | Первый адрес full, % | Априор, % | NLL full | NLL априора | Верный порядок full, % | Порядок априора, % |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(truthrows)}

Разность точности {pc(t["hit"]-null["hit"])} п.п. при прогнозе +8. Выигрыш NLL {dec(null["nll"]-t["nll"],3)} нат при прогнозе 0,10. В среднем на карте {dec(t["alts"])} назначений имели положительную массу выше 1e−12. На {ex["name"]} вероятность фактического первого намеренного адреса равнялась {dec(ex["full"]["p"],5)}, у априора {dec(ex["prior"]["p"],5)}. Метка B соответствует пустому замыслу. [Все 480 случаев](runs/PL01-maps.jsonl) · [Страты и контрпримеры](runs/PL01-summary.json)

## Вывод из текущего BlindView

В каждой достройке фиксируются видимые клетки и маяки. Для связности добавляются дороги только в неизвестных клетках, отбрасываются необязательные компоненты, перепроверяются обе измеренные дистанции. На первом шаге A совпадает с текущей позицией. Далее остаются до четырёх возможных центров с раскрытым окном в компоненте текущего центра. Отбор A и оценка посещения станции по раскрытой области приближенны. Полная карта и реальные посещения поступают только измерителю и учителю.

| Срез | Снимков | Есть панель, % | Истинный A возможен, % | A вошёл в выбранные, % | Миров | Пар (G,s) | Нулевой вес full среди панелей, % |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(coverage)}

| Вес пар | Первый намеренный адрес, % | NLL | Текущая цель, % | NLL | Первый ход, % | Ход при наличии панели, % | Эфф. пар | Эфф. миров | Макс. масса мира, % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(compare)}

На {diag["maps"]} картах использованы {diag["snapshots"]} фактических снимков. Панель построена для {diag["covered"]}, на {diag["no_mass"]} из них у всех пар полный вес нулевой. После отказа актор возвращается к равному взвешиванию или к базовой политике при отсутствии геометрий. В диагностике отсутствие панели даёт одинаковый промах всем режимам. NLL ограничен снизу по вероятности 1e−12. Средние сначала считаются внутри карты. При полной геометрии и старте скрытый порядок остаётся неоднозначным.

В {diag["different"]} покрытых снимках изменилась физическая рекомендация между full и uniform. Разность точности первого действия {pc(a)} п.п. при прогнозе +2, первичного адреса {pc(b)} п.п. при положительном прогнозе. {local} Uniform сохраняет тот же внутригеометрический вывод по меткам. NoB снимает только дальний ранг, сохраняя d≥10. Density делит на вероятность равномерного B и координат при том же числе дорог. Предложения уже учитывают маяки, что ограничивает вероятностную интерпретацию повторного взвешивания. [Сырые снимки и SHA миров](runs/PL02d-diagnostic.jsonl) · [Сводка и численности](runs/PL02d-summary.json) · [Неудачные случаи](runs/PL02d-counterexamples.json)

## Штатная разработочная сотня

| Стадия | Финиш | Исчерпано топливо | Поломка | Лимит | Команд с панелью, % | Команд с нулевой массой, % |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(native)}

| Сравнение | Приобретено | Потеряно | Изменился первый ход | Изменились команды поездки |
|---|---:|---:|---:|---:|
{chr(10).join(pairs)}

{changed}

| Семейство, 10 карт | E56 | После учителя | После RL | Uniform | Покрытие снимков T01, % |
|---|---:|---:|---:|---:|---:|
{chr(10).join(families)}

Заморожен {sel}, SHA-256 `{key}`. Разность к E56 {rlscore-base:+d} при прогнозе +2; к supervised {rlscore-slscore:+d} и к matched uniform {rlscore-uniform:+d} при прогнозе +1. Независимый актор воспроизвёл {iv["matched"]}/100 полных маршрутов, {iv["commands"]} команд и счёт {iv["score"]}/100. [Поимённые сравнения](runs/comparison.json) · [Независимый повтор]({iv["link"]})

Учитель использовал {fit} состояний 500 T01-карт. Новый RL исполнил {train["pairs"]} пар целых T01. Стохастический актор достиг B {train["sampled"]} раз, замороженный контроль {train["control"]}. Приобретено {train["gains"]}, потеряно {train["losses"]}. Норма первого градиента возврата на CUDA {dec(p0["grad"],5)}, при обнулённых преимуществах {dec(p0["zero"],5)}. Максимальное изменение физической вероятности на одинаковых входах {dec(p0["prob_delta"],5)}. Один seed и отбор по одной dev-сотне ограничивают обобщение. [Пилот CUDA](runs/PL03p-updates.jsonl) · [Разбиение и SHA](runs/split-sha.json) · [Публичный актор](policy_impl.py)
"""
    matched={v["control"]:v for v in c["paired"] if v["test"]==sel}
    sl_changes=len(matched[sl]["changed_commands"])
    b_control=matched["PL04-noB"]
    text+=f'\nВ сравнении RL с учителем команды изменились на {sl_changes} из 100 карт. Выключение множителя дальнего B изменило команды на {len(b_control["changed_commands"])} картах. При его включении дополнительно достигли B на {len(b_control["gains"])} картах и потеряли финиш на {len(b_control["losses"])}. Поэтому сравнение с uniform характеризует вес размещения в целом. Самостоятельный выигрыш от ранга B на этой сотне не обнаружен.\n'
    counts=d["full_covered_positive"]
    text+=f'\nВ среднем на покрытом снимке положительный полный вес получили {dec(counts["mean"])} пар из {dec(d["uniform_covered_positive"]["mean"])}. Для этих условных средних представлены {counts["maps"]} из {diag["maps"]} карт T01. По всем снимкам среднее число пар с расстоянием A–B меньше 10 составило {dec(d["short_pairs"]["mean"])}.\n'
    timing=[]
    msk=timezone(timedelta(hours=3))
    for phase in ("PL-M","PL01","PL00","PL02d","PL02s","PL03p","PL03","PL04"):
        start=read(phase+"-started.json")["time"]
        end=read(phase+"-complete.json")["time"]
        clock=lambda ts:datetime.fromtimestamp(ts,msk).strftime("%H:%M:%S")
        timing.append(f"| {phase} | {clock(start)} | {clock(end)} | {dec((end-start)/60,2)} |")
    text+="\n## Время зарегистрированных фаз, 3 декабря 2026 г.\n\n| Фаза | Начало, МСК | Окончание, МСК | Минут |\n|---|---:|---:|---:|\n"+"\n".join(timing)+"\n"
    text+="\nПроверяющий также пересчитал точность и NLL из первичных строк и сверил возвраты на всех 256 парах T01. [Независимый пересчёт диагностики](evaluation/pl-held-independent.json) · [Независимая сверка возвратов](evaluation/PL05-paired-returns.json).\n"
    text+="\n## Следующая гипотеза\n\nНа T01 можно отдельно проверить, предсказывает ли вес размещения полезность физического хода в тех снимках, где full и uniform дают разные советы. Учитель мог бы из одного и того же состояния выполнить оба первых хода с одинаковой замороженной политикой продолжения до штатного исхода. Такая пара даёт метку изменения финиша даже тогда, когда первый намеренный адрес узнать однозначно нельзя. Для этого предложения нужны новая регистрация и отдельные поездки.\n"
    text=text.replace(f'Учитель использовал {fit} состояний 500 T01-карт.',f'Для обучения с учителем использована выборка из {fit} состояний на 500 картах T01.').replace(f'{iv["commands"]} команд и счёт',f'последовательности всех {iv["commands"]} команд и счёт')
    (p/"results.md").write_text(text.replace("нулевой; общая","нулевой. Общая").replace("при прогнозе +2; к supervised","при прогнозе +2, к supervised"),encoding="utf-8")
if __name__=="__main__":main()
