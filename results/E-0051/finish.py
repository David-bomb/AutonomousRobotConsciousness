"""Write the E51 report from raw phase files and the independent replay."""
from pathlib import Path
import json
import hashlib
import math
import numpy as np
p=Path(__file__).resolve().parent
r=p/"runs"
def read(n):return json.loads((r/n).read_bytes())
def rows(n):return [json.loads(v) for v in (r/n).read_bytes().splitlines()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pct(v):return f"{100*v:.2f}".replace(".",",")
def real(v):return f"{v:.4f}".replace(".",",")
def signed(v):return f"{v:+d}".replace("-","−")

def main():
    c=read("comparison.json");chosen=c["selected"];sup=c["supervised"]
    s=c["scores"];score=lambda t:s[t]["success"]
    held=read("PP02-diagnostic-summary.json")
    stats=rows("PP02-diagnostic.jsonl")
    ex=read("PP02-counterexamples.json")
    verified=read("independent-result.json")
    stages=[]
    for tag,a in s.items():
        statuses=a["statuses"];add=c["addresses"].get(tag)
        changed="—" if add is None else pct(add["changed"]/add["steps"])
        stages.append(f'| {tag} | {a["success"]} | {statuses.get("EMPTY",0)} | {statuses.get("BROKEN",0)} | {statuses.get("LIMIT",0)} | {changed} |')
    gains=[]
    for a in c["paired"]:
        gains.append(f'| {a["control"]} | {len(a["gains"])} | {len(a["losses"])} | {len(a["changed"])} |')
    families=[f'| {f} | {n} | {s[sup]["families"][f]} | {s[chosen]["families"][f]} |' for f,n in s["PP00-reference"]["families"].items()]
    diagnostic=[]
    for mode,m in held.items():
        rr=[v for v in stats if v["mode"]==mode]
        diagnostic.append(f'| {mode} | {real(m["brier"]["mean"])} | {pct(m["no_path"]["mean"])} | {pct(m["any_turn_success"]["mean"])} | {pct(m["chosen_success"]["mean"])} | {pct(m["shortest_address"]["mean"])} | {pct(m["shortest_action"]["mean"])} |')
    raw=held["joint"]
    dB=held["mixed"]["brier"]["mean"]-raw["brier"]["mean"]
    first=rows("PP03p-updates.jsonl")[0]
    train=" и ".join(f'{k} {a["sampled"]}/{a["maps"]} у нового актора против {a["control"]}/{a["maps"]} у E44' for k,a in c["train"].items())
    pr=read("PP03-selected.json")
    frequency=c["addresses"][chosen]
    rr=[z for z in stats if z["mode"]=="joint"]
    calibration=read("route-calibration.json")["joint"]
    opportunities=calibration["counts"]
    collapsed=sum(z["coverage"]["worlds"]==1 for z in rr)
    legrows=[]
    for mode in ("joint","mixed"):
        sample=[z["coverage"] for z in stats if z["mode"]==mode]
        for leg in ("leg2","leg3"):
            possible,started,survived=np.sum([v[leg] for v in sample],axis=0)
            legrows.append(f'| {mode} | {leg[-1]} | {int(possible)} | {int(started)} | {survived:.1f} |')
    failed=np.array([z["failed_leg"] for z in rr]).sum(0)
    coverage=sum(z["any_teacher"] for z in rr)
    counter=(f'{ex[0]["name"]}, шаг {ex[0]["step"]}. У истинного учителя есть выполнимая пара, ансамбль ошибочно признал несвязными {ex[0]["false_blocked"]} выполнимых пар, а выбранная актором пара не доживает до B.' if ex else 'Заданный критерий контрпримера не встретился.')
    motor=[]
    for phase in ("before","supervised","rl"):
        m=read("PP06-"+phase+"-score.json")
        same=m["compared_same_weight"];base=m["compared_E44"]
        motor.append(f'| {phase} | {m["score"]} | {len(base["gains"])}/{len(base["losses"])} | {len(same["gains"])}/{len(same["losses"])} | {len(m["first_divergence"])} |')
    motor_final=m
    report=f"""# E-0051 · выбор полного маршрута по совместным картам и скрытым запасам

**Замороженная политика {chosen} достигла B на {score(chosen)}/100 dev-карт.** Исходная E44 дала {score("PP00-reference")}/100, новый планировщик до обучения {score("PP00-before")}/100, после supervised {score(sup)}/100. При фиксации первого адреса на выборе G05 получилось {score("PP04-pinned")}/100, при перестановке плеч {score("PP04-mixed")}/100. SHA-256 замороженных весов `{pr["sha256"]}`. [Веса](runs/frozen.pt) · [Манифест штатного API](runs/PP05-handoff.json)

Из одного BlindView выбираются конкретное первое место, возможная вторая станция и физический ход на маршруте к B. В каждой частице проверяются встреченные станции, раннее попадание на B и достаточность предполагаемых остатков топлива и исправности с учётом чётности следующего расхода. Детерминированные продолжения в равнодлинных развилках — ограничение этого семейства планов. Новый выбор первого адреса разошёлся с G05 на {frequency["changed"]} из {frequency["steps"]} команд ({pct(frequency["changed"]/frequency["steps"])}%), при равном весе карт — {pct(frequency["map_average"])}%. Различие встречалось на {frequency["any_changed_maps"]} картах. [Актор](policy_impl.py) · [Разбор физических плеч](plans.cpp)

## Нативные исходы

| Стадия | Финиш | Топливо | Исправность | Лимит | Смена первого адреса, % команд |
|---|---:|---:|---:|---:|---:|
{chr(10).join(stages)}

| Контроль для {chosen} | Приобретено | Потеряно | Изменились команды |
|---|---:|---:|---:|
{chr(10).join(gains)}

| Семейство dev | E44 | После учителя | После RL |
|---|---:|---:|---:|
{chr(10).join(families)}

Разность финишей относительно E44 {signed(score(chosen)-score("PP00-reference"))} при прогнозе +3. Относительно собственного supervised {signed(score(chosen)-score(sup))}, pinned {signed(score(chosen)-score("PP04-pinned"))}, mixed {signed(score(chosen)-score("PP04-mixed"))}, при прогнозе +1 для каждого сравнения. Все стадии используют одну dev-сотню; зарегистрированный отбор между четырьмя RL-снимками ограничивает обобщение. Независимый повтор дал {verified["score"]}/100, совпало {verified["matched"]} полных маршрутов и {verified["commands"]} команд. [Парные первичные исходы](runs/comparison.json) · [Независимый повтор]({verified["link"]})

## Что распознал планировщик

После результатов PP00 и до результатов PP02/PP03 дополнительно зарегистрирован PP06. Если E51 сохраняет первый адрес G05, исполняется точная команда E44; если адрес изменился, исполняется команда E51 к выбранному полному плану. Для каждой стадии тензоры E44 проверены на равенство исходным. У всех маршрутов, отличающихся от E44, первая различная физическая команда пришлась на смену адреса. Дальнейшие команды действуют в уже изменившихся состояниях. С финальными весами разность к основному joint составила {signed(motor_final["score"]-score(chosen))} финишей при вторичном прогнозе +2. Этот контроль сохраняет ранее выбранный основной снимок. [Регистрация PP06](protocol-motor.md) · [Независимый допуск](evaluation/motor-review.md) · [Первое расхождение и парные исходы](runs/PP06-rl-score.json)

| Вес в PP06 | Финиш | Приобретено/потеряно к E44 | Приобретено/потеряно к joint той же стадии | Изменились команды к E44, карт |
|---|---:|---:|---:|---:|
{chr(10).join(motor)}

### Выполнимость маршрутов на удержанном train

| Панель | Brier выполнимости пары | Нет пути в панели, % | Есть выполнимый ход в выбранном плане, % | Выбранная пара доживает, % | Кратчайший первый адрес, % | Кратчайший первый ход, % |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(diagnostic)}

Диагностика использует {len(rr)} сохранённых снимков на 160 целых train-картах. На {coverage} снимках присутствует кратчайшая выполнимая учительская пара. Brier усреднён сначала по законным планам и ходам снимка, затем по снимкам карты и по картам. Снижение Brier joint против mixed составило {real(dB)} при прогнозе 0,01. Совместное условное распределение резервов дало logloss {real(raw["ce"]["mean"])} против {real(math.log(50))} у равномерного. В совместных частицах среди геометрически неудачных пар число первых обрывов на плечах 1/2/3 составило {int(failed[0])}/{int(failed[1])}/{int(failed[2])}. Это счёт пар и частиц. [Удержанная диагностика](runs/PP02-diagnostic-summary.json) · [Исходные строки](runs/PP02-diagnostic.jsonl)

Дополнительное сопоставление уже записанных прогнозов с учителем показывает сильное занижение вероятности. При равном весе карт средний прогноз joint составил {pct(calibration["map_balanced_mean_prediction"])}%, фактическая доля выполнимых пар — {pct(calibration["map_balanced_true_rate"])}%. Постоянный прогноз 0,5 имеет Brier 0,25. На {opportunities["ties_between_first_addresses"]} снимках несколько разных первых адресов были одинаково кратчайшими у учителя. На {opportunities["needs_different_address_to_survive"]} снимках из {coverage} выживание требовало сменить адрес G05. После supervised актор сменил его на {opportunities["changed_when_essential"]} таких снимках, выполнимую пару выбрал на {opportunities["survived_when_change_essential"]}. Эти цифры относятся к детерминированным продолжениям учителя и сохранённым состояниям. [Калибровка и возможности смены станции](runs/route-calibration.json)

После фильтра датчиков на {collapsed} из {len(rr)} снимков все восемь индексов ссылались на одну и ту же частицу. В этих случаях перестановка плеч сохраняет тот же путь. В таблице последнего столбца каждый геометрически начатый переход взвешен по вероятности дожить до его начала при предсказанных запасах. Скрытые запасы и скрытая геометрия моделируются раздельно при одном публичном наблюдении. Их действительная зависимость и округление верхнего ресурсного бина до 90 ограничивают калибровку.

| Панель | Плечо | Назначено, пар–частиц | Геометрически начато | Суммарная масса начала с запасами |
|---|---:|---:|---:|---:|
{chr(10).join(legrows)}

{counter} Ранний B может сделать несколько номинальных порядков эквивалентными. Резервный оптимистический расчёт и приор G05 продолжают ранжировать физические команды при пустой панели. [Контрпримеры](runs/PP02-counterexamples.json) · [Независимая проверка граничных случаев](evaluation/protocol-review.md)

## Данные и GPU-RL

На T00/T01 воспроизведены полные записанные train-поездки E44 для 780 fit и 160 diagnostic карт. Только учитель видит точную карту, текущие остатки и фазу. Скрытые метки находятся в регистраторе train. Актор получает публичные компоненты BlindView и параметры модели. Математические проверки включают границу расхода, промежуточный сервис, ранний B и отсутствие второй части пути. [Разбиение и SHA](runs/split-sha.json) · [Учительские поездки](runs/PP01-trips.jsonl) · [Математические проверки](runs/PP-M-result.json)

Выполнены 384 пары штатных поездок с одинаковыми условиями для текущего стохастического планировщика и детерминированного E44. Финиши на train — {train}. В первом CUDA-пакете нормы градиентов награды у голов плана и хода {real(first["reward_grad"][0])} и {real(first["reward_grad"][1])}. С нулевым преимуществом обе нормы равны нулю. Изменения вероятностей полного плана, первого адреса и физического хода составили {", ".join(real(v) for v in first["probability_shift"])}. Обе головы обновлялись по исходам законченных поездок. [Пилот CUDA](runs/PP03p-updates.jsonl) · [Полные журналы RL](runs/PP03-train.jsonl) · [Предварительные критерии](protocol.md)
"""
    (p/"results.md").write_text(report,encoding="utf-8")
if __name__=="__main__":main()
