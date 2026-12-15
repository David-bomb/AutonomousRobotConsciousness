"""Write the E44 report from finished stages and the independently supplied verdict."""
from pathlib import Path
import json
import statistics

p=Path(__file__).resolve().parent
r=p/"runs/registered"
def read(name): return json.loads((r/name).read_bytes())
def lines(name): return [json.loads(s) for s in (r/name).read_bytes().splitlines()]
def pct(x): return f"{100*x:.2f}".replace(".",",")
def real(x): return f"{x:.3f}".replace(".",",")
def sign(n): return f"{n:+d}".replace("-","−")
def score(tag): return comparison["scores"][tag]["success"]

comparison=read("comparison.json")
static=read("JM02d-summary.json")
pick=read("JM04-selected.json")
sl=read("JM03-selected.json")
replay=read("independent-result.json")
chosen=pick["tag"]; final=score(chosen)
diagnostic=static["sections"]["all"]
route=[]
for tag,v in comparison["scores"].items():
    s=v["statuses"]
    route.append(f'| {tag} | {v["success"]} | {s.get("EMPTY",0)} | {s.get("BROKEN",0)} | {s.get("LIMIT",0)} |')
movement=[]
families=[]
for family,n in comparison["scores"]["JM00b"]["families"].items():
    families.append(f'| {family} | {n} | {comparison["scores"][sl["tag"]]["families"][family]} | {comparison["scores"][chosen]["families"][family]} |')
for c in comparison["comparisons"]:
    movement.append(f'| {c["first"]} | {len(c["gains"])} | {len(c["losses"])} | {len(c["changed"])} |')
panels=[]
for name,entry in diagnostic.items():
    m=entry["means"]
    panels.append(f'| {name} | {pct(m["exact_F"])} | {pct(m["exact_R"])} | {pct(m["pair_exact"])} | {pct(m["no_exact"])} | {pct(m["filtered_hit_target"])} | {pct(m["filtered_mass_target"])} |')
coverage=[]
for name,entry in diagnostic.items():
    m=entry["means"]
    coverage.append('| '+name+' | '+' | '.join(pct(m["reach_"+k])+" / "+real(m["brier_"+k]) for k in ("B","F","R"))+' |')
timing=lines("JM02d-timing.jsonl")
times=[]
for mode in ("joint","independent","single"):
    rows=[v for v in timing if v["mode"]==mode]
    times.append(f'{mode} {1000*statistics.median(v["seconds"] for v in rows):.1f} мс'.replace(".",","))
example=max(read("JM02d-counterexamples.json"),key=lambda row:row["modes"]["joint"]["keep"])
n=example["modes"]["joint"]["keep"]
sh=read("repeat-audit.json")
pilot=lines("JM04p-updates.jsonl")[0]
banks=[]
for name,b in comparison["train"].items():
    banks.append(f'{name} {b["sampled"]}/{b["n"]} стохастическим актором и {b["control"]}/{b["n"]} у детерминированного G05')
frozen=pick["sha256"]
rendered=f"""# E-0044 · совместное восстановление скрытых дорог

**Совместная панель дала {pct(diagnostic["joint"]["means"]["filtered_hit_target"])}% правильных первых ходов к конкретной цели на удержанных train-картах. Перемешивание частиц поклеточно снизило точность до {pct(diagnostic["independent"]["means"]["filtered_hit_target"])}%. На полном dev получено {score("JM00b")} финиша до обучения, {sl["success"]} после учителя и {final} после собственного GPU-RL.** Заморожен {chosen}, SHA-256 `{frozen}`. [Веса](runs/registered/frozen.pt) · [Манифест воспроизведения](runs/registered/JM06-handoff.json)

## Что восстановила сеть

Четыре прохода свёрточной сети заполняют скрытые клетки четырёх цветовых классов. Каждая из восьми частиц обусловлена результатами её предыдущих проходов. Известные клетки, маяки и B закреплены. Контроль independent использует те же восемь карт, переставляя частицы отдельно для каждой координаты с фиксированным шумом. Жёсткое равенство поклеточных долей проверено до фильтрации датчиками. В single взята одна карта с порогом 4/8. Число неизвестных, оказавшихся дорогой, само по себе не определяет, образуют ли эти клетки проезд. [Политика](policy_impl.py) · [Вычисление кратчайших первых ходов](roads.cpp)

На 1 280 снимках 160 удержанных T00/T01-карт все {static["known_checked"]:,} проверок наблюдаемых клеток согласуются с истинной картой. На первых снимках всех 160 карт новые экземпляры генератора повторили панели. BFS на истинной карте независимо сверен со штатным обходом на этих же первых снимках. Скрытые поклеточные доли дали одинаковую для joint/independent ошибку Brier {real(static["hidden_cell_brier"])}. Каждый показатель ниже сначала усреднён внутри карты. Top-1 допускает все истинно кратчайшие первые ходы. Нулевой голос у достижимой цели считается промахом. [Первичные наблюдения](runs/registered/JM02d-observations.jsonl) · [Сводка и страты по числу доступных служб](runs/registered/JM02d-summary.json)

| Панель | Точное F, % | Точное R, % | Точны оба, % частиц | Нет точной частицы, % снимков | Top-1 к цели, % | Масса верных ходов, % |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(panels)}

Жёсткая проверка пары датчиков использует обе длины из текущей позиции. При отсутствии точной пары голосование получает мягкие веса по сумме ограниченных ошибок. Сырые доли совпадения посчитаны до взвешивания. У joint преимущество в совпадении обоих показаний +{pct(static["paired"]["pair_exact"]["difference"])} п.п. при прогнозе +3. Выигрыш по top-1 +{pct(static["paired"]["filtered_hit_target"]["difference"])} п.п. превысил прогноз +2. Покартовый top-1 вырос на {static["paired"]["filtered_hit_target"]["gain_maps"]} картах и снизился на {static["paired"]["filtered_hit_target"]["loss_maps"]}. В числе контрпримеров {example["name"]}, шаг {example["step"]}. На нём {n}/8 частиц точно воспроизвели оба показания, однако взвешенный первый ход к индивидуальной цели отклонился от множества истинно кратчайших ходов. [Контрпримеры](runs/registered/JM02d-counterexamples.json)

| Панель | Доступность B, % / Brier | Доступность F, % / Brier | Доступность R, % / Brier |
|---|---:|---:|---:|
{chr(10).join(coverage)}

Медианное время одного полного решения на одном CPU-потоке при новых экземплярах актора и общих прогретых таблицах, по 160 исходных снимков на режим — {", ".join(times)}. Joint и independent используют одинаковые четыре прохода и восемь BFS при выборе между командами. Single использует один BFS. [Индивидуальные измерения](runs/registered/JM02d-timing.jsonl)

## Перенос в штатный маршрут

| Зачётная фаза | Финиш из 100 | Топливо | Исправность | Лимит |
|---|---:|---:|---:|---:|
{chr(10).join(route)}

| С чем сравнивается {chosen} | Приобретено | Потеряно | Изменились команды или исход |
|---|---:|---:|---:|
{chr(10).join(movement)}

| Семейство dev | G05 | После учителя | После RL |
|---|---:|---:|---:|
{chr(10).join(families)}

Разность выбранного RL к исходному G05 составила {sign(final-score("JM00b"))} финишей при прогнозе +2, к выбранному учителю {sign(final-sl["success"])} при прогнозе +1, к тем же весам с независимыми клетками {sign(final-score("JM05-independent"))} при прогнозе +1. Фактический {chosen} выбран по финишам из четырёх предусмотренных RL-снимков. Независимый повтор дал {replay["score"]}/100, совпало {replay["matched"]} полных маршрутов и {replay["commands"]} команд. [Парные выигрыши и потери](runs/registered/comparison.json) · [Независимый вердикт]({replay["link"]})

Последующее сопоставление уже записанных команд G05 с метками тех же 1 280 снимков даёт 1 088 верных первых ходов у G05. Совместный совет исправил 65 его ошибок и ошибся на 190 снимках, где G05 уже верно выбрал направление. Это ограничивает пользу прямого следования совету. Смена конечной политики зависит ещё от допуска G05, выбора конкретной станции и накопления ошибок за поездку. Перемешивание JM05 проверяет вклад представления при одних и тех же обученных весах. [Таблица сопряжённости](runs/registered/advice-comparison.json)

## Происхождение данных и обновлений

Исходный контроль — G05. По 500 T00 и 3 000 T01 fit-карт дали 27 795 снимков для восстановления. 60 T00 и 100 T01 диагностических карт отложены целиком. Физическая голова обучалась на 3 886 снимках с допустимой учительской меткой. В RL на очередных 128 T00 и 384 T01 проведено по стохастической поездке и контрольной поездке G05 с полными штатными исходами. Финиши на train — {"; ".join(banks)}. [Список карт и SHA](runs/registered/split-sha.json) · [Сбор снимков](runs/registered/JM01b-trips.jsonl) · [Возвраты пилота](runs/registered/JM04p-train.jsonl) · [Возвраты основной серии](runs/registered/JM04-train.jsonl)

Первый RL-пакет дал нормы градиента возврата {real(pilot["grad"][0])} и {real(pilot["grad"][1])} у новой головы и G05.turn. С обнулёнными преимуществами обе нормы равны нулю. На тех же входах максимальное изменение вероятности команды достигло {real(pilot["prob_delta"])}. Градиент вычислен по вероятностям выбранных команд при фиксированных картах частиц и преимуществах из завершённых поездок. Версии — Python 3.13.2, PyTorch 2.8.0+cu129, NumPy 2.2.6, SciPy 1.17.1. Один seed и отбор по одной многократно используемой dev-сотне ограничивают обобщение. [Измерения CUDA](runs/registered/JM04p-updates.jsonl) · [Обновления основной серии](runs/registered/JM04-updates.jsonl)

Исходные JM00 и JM01 сохранены как отклонения по хронологии общего реестра. Карточка и рецензия предшествовали поездкам, но строка общего журнала была внесена позднее. Начатый на первом сборе JM02 остановлен. JM00b/JM01b проспективно зарегистрированы и полностью повторены. Проверка сопоставила все {sh["matches_dev"]} dev-трасс, {sh["matches_train"]} train-поездок и {sh["matches_snapshots"]} BlindView. Зачётный генератор инициализирован заново и использовал только файлы повтора. [Регистрация повтора](protocol-repeat.md) · [Проверка идентичности](runs/registered/repeat-audit.json) · [Первоначальный CUDA-пилот](runs/JM02-pilot.json) · [Зачётный CUDA-пилот](runs/registered/JM02r1-pilot.json)
"""
(p/"results.md").write_text(rendered.replace("109,840","109 840").replace("; T01"," и T01"),encoding="utf-8")
