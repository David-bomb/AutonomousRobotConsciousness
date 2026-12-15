"""Render registered E62 results from the complete paired logs and independent replay."""
from pathlib import Path
import math
import json
p=Path(__file__).resolve().parent
r=p/"runs"
def read(n):return json.loads((r/n).read_bytes())
def rows(n):return [json.loads(v) for v in (r/n).read_bytes().splitlines()]
def dec(v,n=2):return f"{v:.{n}f}".replace(".",",").replace("-","−")
def pct(v):return dec(100*v)
def main():
    c=read("comparison.json");sel,sl=c["selected"],c["supervised"];scores=c["scores"]
    mathcheck=read("CT-M-result.json");d=read("CT01-summary.json");a=d["sections"]["all"]
    iv=read("independent-result.json");weight=read("CT03-selected.json")["sha256"]
    slscore=scores[sl]["success"];rlscore=scores[sel]["success"];open_score=scores["CT04-open"]["success"]
    def stat(k):return pct(a[k]["value"])
    values=[]
    for tag,s in scores.items():
        z=s["statuses"]
        values.append(f'| {tag} | {s["success"]} | {z.get("EMPTY",0)} | {z.get("BROKEN",0)} | {z.get("LIMIT",0)} | {pct(s["covered"]/s["steps"])} |')
    pairrows=[]
    for pair in c["paired"]:
        pairrows.append(f'| {pair["test"]} к {pair["control"]} | {len(pair["gains"])} | {len(pair["losses"])} | {len(pair["changed_first"])} | {len(pair["changed_commands"])} |')
    pair=c["paired"][-1]
    result={x["name"]:x for x in rows(sel+"-dev.jsonl")}
    comparison={x["name"]:x for x in rows("CT04-open-dev.jsonl")}
    cases=[]
    for n in pair["gains"]+pair["losses"]:
        v,u=result[n],comparison[n]
        t=next((i+1 for i,(l,r) in enumerate(zip(v["moves"],u["moves"])) if l!=r),"—")
        cases.append(f'| {n} | {u["status"]}, {u["steps"]} | {v["status"]}, {v["steps"]} | {t} |')
    switches=("Для следующих карт поменялся факт финиша.\n\n| Карта | Open, исход и шаги | Contingent, исход и шаги | Первая разная команда |\n|---|---|---|---:|\n"+"\n".join(cases)
        if cases else "Факт финиша совпал на всех ста картах.")
    by_family=[]
    for family,before in scores["CT00-contingent"]["families"].items():
        h=d["sections"][family]
        by_family.append(f'| {family} | {before} | {scores[sl]["families"][family]} | {scores[sel]["families"][family]} | {scores["CT04-open"]["families"][family]} | {pct(h["joint_all"]["value"])} |')
    synthetic=[]
    for k,item in mathcheck["examples"].items():
        act=item["action"];name=("N","E","S","W","NE","SE","SW","NW")[act]
        synthetic.append(f'| {k} | {name} | {dec(item["open"][act],5)} | {dec(item["contingent"][act],5)} | {dec(item["clair"][act],5)} |')
    criteria=[]
    for name,value,threshold in (("После RL к before",rlscore-scores["CT00-contingent"]["success"],2),("После RL к supervised",rlscore-slscore,1),("Contingent к open на одних весах",rlscore-open_score,1)):
        criteria.append(f'| {name} | {value:+d} | +{threshold} | {"да" if value>=threshold else "нет"} |')
    train=c["train"];pilot=rows("CT03p-updates.jsonl");ex=read("CT01-counterexamples.json")
    mismatch=""
    if ex:
        u=ex[0];o,x,_=u["first"]
        mismatch=f'В {u["name"]} на шаге {u["step"]} открытый расчёт выбрал {o}, условный — {x} в штатной нумерации от нуля. Реальное следующее наблюдение для хода {x} присутствует в панели: {"да" if u["match"][x] else "нет"}. Учительский ход для этого направления: {"да" if u["teacher"][x]>0 else "нет"}.'
    train_n=sum(z["snapshots"] for z in rows("CT01-shards.jsonl") if z["group"]=="fit")
    s=mathcheck["examples"].get("root_switch")
    root_statement=""
    if s:
        o=max(range(8),key=s["open"].__getitem__);v=max(range(8),key=s["contingent"].__getitem__)
        root_statement=f'На сохранённой решётке строгий максимум первого хода сменился с {o} на {v} в нумерации N,E,S,W,NE,SE,SW,NW от нуля.'
    report=f"""# E-0062 · ценность будущего наблюдения при выборе физического хода

**На 100 штатных картах E18-dev получены {scores["CT00-contingent"]["success"]} финиша до обучения E62, {slscore} после учителя и {rlscore} после собственного CUDA RL.** Заморожен {sel}, SHA-256 `{weight}`. На тех же весах и тех же корневых сценариях при выборе обеих команд заранее счёт составил {open_score}/100. [Снимок](runs/frozen.pt) · [Манифест CT05](runs/CT05-handoff.json)

## Сколько даёт следующее наблюдение

На 160 удержанных T01-картах из {d["snapshots"]} фактических снимков {d["covered"]} имели хотя бы одну достройку, одновременно согласованную с картой памяти и двумя корневыми расстояниями. На остальных снимках использовались нулевые планировочные признаки. На каждом корне фиксируются одни геометрии, гипотезы топлива, исправности и фазы расхода. Каждая оценка продолжения использует восемь вторых команд и один лист, приближённо оценивающий достижение B по пути через конкретные F/R.

| Диагностика, равный вес карт | Значение | Наблюдений | Карт |
|---|---:|---:|---:|
"""
    for key,label,ratio in (("panel_snapshot","Найдена корневая панель, %",True),("some_voi","Хотя бы один строгий выигрыш contingent над open, %",True),("some_clair_gap","Хотя бы один строгий выигрыш clair над contingent, %",True),("root_switch","Изменился лучший первый ход по сырой оценке, %",True),("oracle_teacher_open","Открытый лучший ход среди оптимальных ходов истинного учителя, %",True),("oracle_teacher_contingent","Условный лучший ход среди оптимальных ходов истинного учителя, %",True),("joint_covered","Точное следующее окно и оба датчика в покрытой панели, %",True),("joint_all","Точное следующее окно и оба датчика среди всех допустимых команд, %",True),("joint_true_live","Совместный ключ с живым сценарием среди живых истинных первых ходов с панелью, %",True),("window","Точное следующее окно, % покрытых действий",True),("sensors","Оба следующих датчика, % покрытых действий",True),("singleton_groups","Доля групп с одной геометрией, %",True),("worlds","Геометрий на покрытый снимок",False),("obs_groups","Различимых следующих ключей на покрытое действие",False),("voi","Средний сырой выигрыш contingent над open",False),("clair_gap","Средний сырой выигрыш clair над contingent",False)):
        m=a[key];out=pct(m["value"]) if ratio else dec(m["value"],5)
        report+=f'| {label} | {out} | {m["n"]} | {m["maps"]} |\n'
    report+=f"""
Прогноз о положительной ценности на 5% покрытых снимков дал {stat("some_voi")}%. Всего таких снимков {d["positive"]}. Прогноз покрытия в 40% дал {stat("joint_covered")}% покрытых действий. Внутренний выигрыш мал в единицах листа. Совпадение истинного ключа означает присутствие хотя бы одной подходящей частицы. Каждая геометрия скрещена с восемью вариантами скрытых ресурсов и фазы расхода, поэтому одна геометрия в группе может содержать несколько несовместимых по продолжению состояний. {mismatch} [Покартовые исходные снимки](runs/CT01-diagnostic.jsonl) · [Полные значения U, SHA и локаторы](runs/CT01-shards.jsonl) · [Контрпримеры](runs/CT01-counterexamples.json)

## Два ограничения на знание второй команды

Open выбирает одну вторую команду для всех сценариев данного первого действия. Contingent выбирает одну вторую команду внутри каждого класса одинаковых будущих публичных наблюдений. Индивидуальный выбор для каждого скрытого мира и запаса даёт диагностическую верхнюю границу clair на train и искусственных решётках. Терминальные строки сохраняют исходную вероятность и одинаковую ценность при всех продолжениях.

| Пример при заданном первом действии | Ход | Open | Contingent | Clair |
|---|---|---:|---:|---:|
{chr(10).join(synthetic)}

{root_statement} На независимом примере рецензента после общего хода на север экипажи с разными остатками топлива и исправности получают полностью одинаковый BlindView. Запад спасает одного, восток другого. Для двоичного выигрыша «жив после двух» open и contingent равны 1/2, индивидуальная граница равна 1. Вторая проверка оставляет одинаковое окно и меняет только будущую дальность F. Сверено {mathcheck["native_pairs"]} комбинаций двух команд с настоящей физикой малых решёток и независимым расчётом листа. [Решётки, U и решения по группам](runs/CT-M-result.json) · [Письменное обсуждение](evaluation/protocol-review.md)

## Полные поездки

| Стадия | Финиш | Исчерпано топливо | Поломка | Лимит | Команд с панелью, % |
|---|---:|---:|---:|---:|---:|
{chr(10).join(values)}

| Сравнение | Приобретено | Потеряно | Изменился первый ход | Изменились команды поездки |
|---|---:|---:|---:|---:|
{chr(10).join(pairrows)}

{switches}

| Семейство, 10 dev-карт | Before | SL | RL | Open после RL | Истинный ключ на всех разрешённых T01-ходах, % |
|---|---:|---:|---:|---:|---:|
{chr(10).join(by_family)}

| Первичный прогноз на dev | Фактическая разность | Порог | Выполнен |
|---|---:|---:|---|
{chr(10).join(criteria)}

Независимый запуск замороженного актора через публичный API воспроизвёл {iv["matched"]}/100 полных маршрутов, {iv["commands"]} команд и счёт {iv["score"]}/100. [Поимённые сравнения](runs/comparison.json) · [Независимый протокол]({iv["link"]})

## Обучение и границы результата

Только генератор достроек унаследовал веса после обучения E56 на T01. Физический выход E62 обучен отдельно на {train_n} учительских снимках 500 fit-карт. Истинные ресурсы и карты доступны учителю и внешнему измерителю. В {train["pairs"]} парных полных T01-поездках стохастический актор достиг B {train["sampled"]} раз, замороженный контроль — {train["control"]}. Приобретено {train["gains"]}, потеряно {train["losses"]}. Первая CUDA-партия дала норму градиента {dec(pilot[0]["grad"],5)}, при занулении преимуществ {dec(pilot[0]["zero"],5)}. Изменение физических вероятностей на одинаковых входах {dec(pilot[0]["prob_delta"],5)}. Один seed и выбор по той же dev-сотне ограничивают обобщение.

Число совместимых миров ограничено восемью, веса этих миров равны. Лист использует короткий перечень маршрутов и начисляет пополнение на явно выбранных адресах. Неучтённый сервис по пути меняет истинную достижимость при малом остатке. При новой команде реальный актор пересчитывает дерево на текущем BlindView. [Код](policy_impl.py) · [Двухшаговая модель](tree.cpp) · [Обновления GPU](runs/CT03p-updates.jsonl) · [Разбиение](runs/split-sha.json) · [Метод сценарных ветвей DESPOT](https://proceedings.neurips.cc/paper_files/paper/2013/hash/c2aee86157b4a40b78132f1e71a9e6f1-Abstract.html)
"""
    (p/"results.md").write_text(report,encoding="utf-8")
if __name__=="__main__":main()
