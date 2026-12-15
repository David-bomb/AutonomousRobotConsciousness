"""Вывести поимённые сравнения с зарегистрированными контролями без новых поездок."""
from collections import Counter
import json
from pathlib import Path
import sys

from repeat_selected import RESULTS, BRANCH, digest


def rows(path):
    data = [json.loads(v) for v in path.read_bytes().splitlines()]
    assert len(data) == 100
    by_name = {r["name"]:r for r in data}
    assert len(by_name) == 100
    return by_name


def compare(current, ref):
    assert set(current) == set(ref)
    wins = losses = 0
    for k, row in current.items():
        wins += row["success"] > ref[k]["success"]
        losses += row["success"] < ref[k]["success"]
    score = sum(r["success"] for r in ref.values())
    return dict(control_success=score,gains=wins,losses=losses,
                net=wins-losses,identical_moves=sum(current[k]["moves"]==v["moves"] for k,v in ref.items()))


def main(name):
    branch = RESULTS / BRANCH[name]
    ev = branch/"evaluation"
    out = ev/name
    runs = branch/"runs"
    pins = json.loads((ev/(name+"-pins.json")).read_bytes())
    actual = rows(out/"outcomes.jsonl")
    result = json.loads((out/"result.json").read_bytes())
    services = json.loads((out/"service-and-commands.json").read_bytes())
    score = sum(r["success"] for r in actual.values())
    assert score == result["score"] == pins["winner"]["success"] and result["matches"] == 100
    assert all(v==100 for v in services["matches"].values())
    if name == "P06":
        controls = {p:runs/p/"episodes.jsonl" for p in ("P00","P02s","P05")}
    else:
        sup=json.loads((runs/"PH02-selected.json").read_bytes())["tag"]
        controls = {p:runs/(p+"-dev.jsonl") for p in ("PH00",sup,"PH05")}
    table = {k:compare(actual,rows(f)) for k,f in controls.items()}
    terminals = Counter(r["status"] for r in actual.values())
    summary = dict(selected=pins["winner"], phases=pins["candidates"], comparison=table,terminal=terminals,
                   references={k:digest(f) for k,f in controls.items()})
    with (out/"paired.json").open("x", encoding="utf-8",newline="\n") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")
    title = f"# {branch.name} · независимый повтор {name}\n\n"
    text = (f"Снимок {pins['winner']['phase']} дал **{score}/100** на фиксированной E-0018 dev. "
            f"У всех 100 карт совпали последовательность команд, длина, статус, заправки и ремонты. "
            f"Сверено {services['commands']} команд. Для каждой карты заново создавались штатная Environment и актор. "
            f"Через публичный load_policy актор получал текущий BlindView, seed Torch равнялся 0, использовался один поток CPU. "
            f"[Первичные трассы](outcomes.jsonl) · [Результаты по семействам](result.json) · [Сверка обслуживания](service-and-commands.json)\n\n")
    text += "| Контроль | Финиши контроля | Приобретено | Потеряно | Полностью совпали команды |\n|---|---:|---:|---:|---:|\n"
    for label,v in table.items():
        text += f"| {label} | {v['control_success']} | {v['gains']} | {v['losses']} | {v['identical_moves']} |\n"
    text += "\n"
    if name == "P06":
        supported = score>=66 and table["P02s"]["net"]>=2
        text += f"Критерий длинного обучения (≥66 финишей и ≥2 сверх P02s) {'выполнен' if supported else 'не выполнен'}. "
    else:
        supported = table["PH00"]["net"]>=2 and table[sup]["net"]>=1 and table["PH05"]["net"]>=1
        text += f"Совместный прогноз по dev-финишам (≥2 сверх PH00, ≥1 сверх PH02 и ≥1 сверх PH05) {'выполнен' if supported else 'не выполнен'}. "
    text += ("Выбор сделан по этой же фиксированной сотне. Независимый повтор устанавливает воспроизводимость выбора и траекторий. "
             "[Проверка отбора](../"+name+"-pins.json) · [Парные сравнения](paired.json)\n\n")
    text += "| Артефакт | SHA-256 |\n|---|---|\n"
    for label,value in (("Замороженные веса",pins["selected_weights_sha256"]),("Эталонные трассы",pins["reference_sha256"]),
                        ("Независимые трассы",digest(out/"outcomes.jsonl")),("Результат",digest(out/"result.json"))):
        text += f"| {label} | `{value}` |\n"
    with (out/"verdict.md").open("x",encoding="utf-8",newline="\n") as f:
        f.write(title+text)
    print(summary)


if __name__=="__main__":
    main(sys.argv[1])
