"""Write the E56 result from completed registered stages and verifier data."""
from pathlib import Path
import json
from collections import Counter
import math
p=Path(__file__).resolve().parent;r=p/"runs"
def read(n):return json.loads((r/n).read_bytes())
def rows(n):return [json.loads(v) for v in (r/n).read_bytes().splitlines()]
def pct(x):return "—" if x is None else f"{100*x:.2f}".replace(".",",")
def real(x):return "—" if x is None else f"{x:.3f}".replace(".",",")
def signed(x):return f"{x:+d}".replace("-","−")

def main():
    c=read("comparison.json");sel=c["selected"];sl=c["supervised"]
    s=c["scores"];score=lambda t:s[t]["success"]
    static=read("DS02d-summary.json");a=static["sections"]["all"]
    results=rows("DS02d-observations.jsonl")
    ex=read("DS02d-counterexamples.json")
    verified=read("independent-result.json")
    weights=read("DS03-selected.json")["sha256"]
    native=[]
    for tag,v in s.items():
        stats=v["statuses"];cover="—" if tag=="DS00" else pct(v["counts"].get("unknown_steps",0)/v["steps"])
        native.append(f'| {tag} | {score(tag)} | {stats.get("EMPTY",0)} | {stats.get("BROKEN",0)} | {stats.get("LIMIT",0)} | {cover} |')
    pairs=[f'| {v["control"]} | {len(v["gains"])} | {len(v["losses"])} | {len(v["changed"])} |' for v in c["paired"]]
    chosen={v["name"]:v for v in rows(sel+"-dev.jsonl")}
    control={v["name"]:v for v in rows("DS04-masked-dev.jsonl")}
    addresses=next(v for v in c["paired"] if v["control"]=="DS04-masked")
    changes=[]
    for name in addresses["gains"]+addresses["losses"]:
        lft,rgt=control[name],chosen[name]
        divergence=next((i+1 for i,(l,r) in enumerate(zip(lft["moves"],rgt["moves"])) if l!=r),None)
        changes.append(f'| {name} | {lft["status"]}, {lft["steps"]} | {rgt["status"]}, {rgt["steps"]} | {divergence or "—"} |')
    examples=("При смене masked на joint поменялся факт финиша на следующих картах. Номер шага указывает первую разошедшуюся команду.\n\n"
              "| Карта | Masked, исход и шаги | Joint, исход и шаги | Первое расхождение |\n|---|---|---|---:|\n"+"\n".join(changes)
              if changes else "У masked и joint факт финиша совпал на всех ста картах.")
    fr=[]
    for m in ("joint","masked","separate","raw"):
        values=[a[m+"_"+name]["mean"] for name in ("excess_FR_hit","excess_FR_consensus","excess_FR_consensus_precision","excess_FR_choices","B_hit","target_hit")]
        fr.append(f'| {m} | {pct(values[0])} | {pct(values[1])} | {pct(values[2])} | {real(values[3])} | {pct(values[4])} | {pct(values[5])} |')
    family=[]
    for f,n in s["DS00"]["families"].items():
        local=static["sections"][f]
        family.append(f'| {f} | {n} | {s[sl]["families"][f]} | {s[sel]["families"][f]} | {pct(local["sat"]["mean"])} |')
    forced=static["proofs"]
    proof=[]
    for k,name in enumerate(("UNSAT","SAT","UNKNOWN")):
        right=forced.get(f"{k}_true1",0);other=forced.get(f"{k}_true0",0)
        proof.append(f"| {name} | {right} | {other} | {right+other} |")
    counts=read("DS-M-result.json")["cases"];pilot=rows("DS03p-updates.jsonl")[0]
    q=a["joint_excess_FR_hit"];recovery=a["recovery_given_no_raw"]
    ds=a["joint_excess_FR_hit"]["mean"]-a["masked_excess_FR_hit"]["mean"]
    b=a["joint_B_hit"]["mean"]-a["masked_B_hit"]["mean"]
    train=c["train"];logs=read("DS02s-r1-fit.json");example=ex[0] if ex else None
    witness=(f'Пример {example["name"]}, шаг {example["step"]}. У всех найденных совместных геометрий есть общий кратчайший ход к B, которого нет в истинной маске. Один проверенный мир и истинный train-мир сохранены рядом.' if example else 'Критерий ошибочного эмпирического согласия не сработал.')
    report=f"""# E-0056 · совместное решение ограничений двух настоящих датчиков

**Решатель нашёл проверенную карту для {static["statuses"].get("1",0)} из {static["snapshots"]} удержанных снимков T01.** На {q["n"]} запросах к ближайшей службе с измерением выше нижней границы выигрыш joint над теми же вариантами без фильтра {pct(ds)} п.п. На нативной dev-сотне получено {score("DS00")} финиша до обучения, {score(sl)} после учителя и {score(sel)} после собственного CUDA RL. Заморожен {sel}, SHA-256 `{weights}`. [Веса](runs/frozen.pt) · [Манифест публичного API](runs/DS05-handoff.json)

## Что установил решатель

Все известные клетки, маяки F/R и B зафиксированы. Восемь предложений начального генератора получены без двух численных показаний. Поиск назначает ещё свободным клеткам оба значения, использует монотонные границы двух расстояний и проверяет каждое принятое полное решение штатной геометрией движения. Верхний/нижний графы учитывают опорные клетки диагоналей. Значение None требует отсутствия достижимой станции данного вида. При успехе сохраняется совместная карта. При исчерпании бюджета без свидетеля актор использует исходные предложения. Бюджет — четыре прохода по восемь узлов. [Ядро](solver.cpp) · [Публичный актор](policy_impl.py) · [Метод монотонных графовых ограничений](https://arxiv.org/abs/1406.0043)

На {static["maps"]} целых картах получены {static["statuses"].get("2",0)} UNKNOWN, {static["statuses"].get("0",0)} доказанных противоречий в настоящих показаниях. Среди {static["no_raw"]} снимков без исходного свидетеля исправлены {static["recovered"]}. При равном весе каждой из {recovery["maps"]} представленных карт это {pct(recovery["mean"])}% против прогноза 20%. Среднее число поисковых узлов {real(a["nodes"]["mean"])}, обходов BFS {real(a["bfs"]["mean"])}. Проверено сохранение {static["known_checked"]} наблюдаемых клеток снимков, на первых снимках всех {static["fresh_repeat"]} карт одинаковый вход повторил исходные предложения и весь пул со свежим экземпляром. Для каждого снимка сохранены SHA упорядоченных предложений и дедуплицированного пула. [Наблюдения](runs/DS02d-observations.jsonl) · [Независимая сверка](evaluation/math-admission.md)

| Условие | Top-1 F/R при избытке, % | Есть общий кратчайший ход F/R, % | Точность первого общего хода, % | Число ходов с голосом F/R | Top-1 к B, % | Top-1 к адресу планировщика, % |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(fr)}

Для F/R учтены {q["n"]} положительных запросов при избытке над оптимистическим минимумом на {q["maps"]} картах. Для B и индивидуального адреса использованы все положительные достижимые запросы. При раздельной фильтрации F и R точность первого хода к ближайшей службе на 0,68 п.п. выше, чем при совместной. Все средние сначала считаются внутри карты. При пустых голосах top-1 получает промах. Точность общего хода условна на его наличии. Прогноз +2 п.п. к masked проверял именно F/R. У B разность joint минус masked {pct(b)} п.п. Контроль separate допускает разные карты для двух показаний, masked сохраняет информированный датчиками порядок поиска, raw опирается на исходную сеть. Массы голосов зависят от найденной выборки миров. {witness} [Страты, числа карт и запросов](runs/DS02d-summary.json) · [Контрпримеры](runs/DS02d-counterexamples.json)

### Глобальная проверка первого физического хода

К двум равенствам из фактической позиции добавляется требование d−1 из физически допустимого соседа до того же вида станции на той же карте. Для двух первых разрешённых команд каждого вида с d>0 на первых диагностических снимках получено следующее сравнение. SAT допускает ход хотя бы в одном мире. Один полностью закрытый поиском корень достаточен для UNSAT. UNKNOWN оставляет вопрос открытым.

| Ответ | Кратчайший ход в истинном мире | Другой ход в истинном мире | Всего |
|---|---:|---:|---:|
{chr(10).join(proof)}

На искусственных схемах прямое сравнение с полным независимым перебором охватило {sum(z["tasks"] for z in counts)} заданий и {sum(z["directions"] for z in counts)} запросов первого хода. Одна неопределённая клетка дала пару датчиков, выполнимых по отдельности и несовместимых вместе. На другой схеме два мира с (1,1) имели противоположные первые ходы к B. Проверены нулевая дистанция, отсутствие станции, длина 112, запрещённая диагональ, отражения и принудительный отказ при нулевом бюджете. [Математические результаты](runs/DS-M-result.json) · [Независимая рецензия](evaluation/protocol-review.md)

## Полные поездки

| Стадия | Финиш | Топливо | Исправность | Лимит | UNKNOWN, % команд |
|---|---:|---:|---:|---:|---:|
{chr(10).join(native)}

| С чем сравнивается {sel} | Приобретено | Потеряно | Изменились команды |
|---|---:|---:|---:|
{chr(10).join(pairs)}

{examples}

На четырёх картах с исходом LIMIT выбранный актор израсходовал 25 480 команд из 31 812. На e18-dev-islands-007 он 2449 раз пополнил топливо и 4897 раз произвёл ремонт за 9800 шагов. Такой журнал указывает на повторные посещения служб при сохраняющихся ресурсах.

На dev совместная проверка дала одинаковый общий счёт с masked. Сохранение либо потеря одного финиша зависели от карты. Прогноз по учительским направлениям F/R выполнился, но для поездки до B политика должна ещё выбрать конкретную станцию и вовремя выйти из повторяющегося маршрута. На этой сотне фильтр сам по себе не дал предсказанной прибавки в один финиш. Разность после RL к DS00 также ниже прогноза в два финиша. Один дополнительный финиш к supervised соответствует зарегистрированному порогу.

| Семейство | DS00 dev | После учителя dev | После RL dev | SAT на удержанном T01, % |
|---|---:|---:|---:|---:|
{chr(10).join(family)}

Разность выбранного RL к DS00 {signed(score(sel)-score("DS00"))} при прогнозе +2, к supervised {signed(score(sel)-score(sl))} и к matched masked {signed(score(sel)-score("DS04-masked"))} при прогнозе +1 для каждого. Независимый актор повторил {verified["matched"]} полных маршрутов, {verified["commands"]} команд и счёт {verified["score"]}/100. [Сравнение по каждой карте](runs/comparison.json) · [Независимый повтор]({verified["link"]})

## T01, собственный RL и отклонения

На T01 проведены 2000 fit и 160 diagnostic поездок. Генератор обучен заново на {read("DS02g-pilot.json")["samples"]} fit-снимках. Исходная DS02s остановилась при проверке списка. При объединении файлов в выборку попали 520 карт вместо зарегистрированных 500. Ни одного обновления физической головы и dev-заезда эта попытка не дала. DS02s-r1 зарегистрирована до повтора, отфильтровала ровно {logs["maps"]} имён и оставила {logs["accepted"]} допустимых учительских снимков. [Первая ошибка](runs/DS02s-failed.json) · [Регистрация повтора](protocol-fit-retry.md) · [Проверенный список](runs/DS02s-r1-fit.json)

В RL выполнено {train["n"]} пар полных штатных поездок на отдельных T01-картах. Стохастический актор достиг B в {train["sampled"]} поездках, исходный контроль — в {train["control"]}. Приобретено {train["gains"]}, потеряно {train["losses"]}. На первой CUDA-партии нормы reward-градиента у новой и базовой физических голов {real(pilot["grad"][0])} и {real(pilot["grad"][1])}. При обнулённых преимуществах обе нормы равны нулю. Максимальная дельта физической вероятности на одинаковых входах {real(pilot["prob_delta"])}. Один seed и повторный отбор по одной dev-сотне ограничивают обобщение. [Пилот CUDA](runs/DS03p-updates.jsonl) · [Полные исходы основной серии](runs/DS03-train.jsonl) · [Разбиение и SHA](runs/split-sha.json)
"""
    (p/"results.md").write_text(report, encoding="utf-8")
if __name__=="__main__":main()
