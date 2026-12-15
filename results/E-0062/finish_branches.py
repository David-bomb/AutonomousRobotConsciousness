"""Separate native-fork report, including both favorable and unfavorable continuations."""
from pathlib import Path
import json
p=Path(__file__).resolve().parent;r=p/"runs"
read=lambda n:json.loads((r/n).read_bytes())
rows=lambda n:[json.loads(x) for x in (r/n).read_bytes().splitlines()]
def dec(v):return "—" if v is None else f"{v:.4f}".replace(".",",").replace("-","−")
def main():
    groups={g:read("CT06t-"+g+"-summary.json") for g in ("fit","diagnostic")}
    held=groups["diagnostic"];s=held["pairs"]["disagreement-contingent-open"]
    out=f"""# E-0062 · настоящая ценность первой команды при одинаковом дальнейшем управлении

Для каждой развилки T01 сохранено одно физическое состояние. Из него выполнены все различные первые команды базы, открытой и условной рекомендаций. После этой команды во всех ветвях действовала одна замороженная CT00-open до настоящего терминала. Базовые ветви полностью воспроизвели команды соответствующих суффиксов исходных поездок.

На свежей диагностической части из {held["maps"]} целых карт найдено {s["snapshots"]} состояний с разными рекомендациями на {s["maps"]} картах. Условное продолжение принесло {len(s["wins"])} финишей и потеряло {len(s["losses"])} относительно открытого. При равном весе карт разность долей финишей составила {dec(s["mean_finish"])}, разность возвратов {dec(s["mean_return"])}. Прогноз требовал хотя бы одного приобретения и положительной покартовой разности. [Протокол до расчётов](protocol-native-branches.md) · [Все ветви диагностики](runs/CT06t-diagnostic-forks.jsonl)

| T01 | Карт | Карт с развилками | Развилок | Разных пар «снимок, карта» со сменой финиша | Пар меток совет/база |
|---|---:|---:|---:|---:|---:|
"""
    for name,g in groups.items():out+=f'| {name} | {g["maps"]} | {g["maps_with_forks"]} | {g["snapshots"]} | {g["distinct_flips"]} | {g["labels"]} |\n'
    out+="\n| Диагностическое сравнение | Состояний | Карт | Приобретено | Потеряно | ↑ Возврат | ↓ Возврат | Средняя по картам разность финишей |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for label,v in held["pairs"].items():
        out+=f'| {label} | {v["snapshots"]} | {v["maps"]} | {len(v["wins"])} | {len(v["losses"])} | {v["return_gains"]} | {v["return_losses"]} | {dec(v["mean_finish"])} |\n'
    out+="\nГруппы с префиксом disagreement включают первые два разных снимка на карте, где советы расходятся. All также включает первый снимок с одинаковыми советами, отличными от базы. После выбора снимка исходы не влияли на его включение. Несколько развилок одной карты статистически зависимы.\n"
    for label,key in (("Приобретение","wins"),("Потеря","losses")):
        if s[key]:
            v=s[key][0];out+=f'\n{label} на {v["name"]}, шаг {v["step"]}. Первая команда open {v["control"]} дала {v["control_status"]}, contingent {v["advice"]} дала {v["advice_status"]}. Команды нумеруются N,E,S,W,NE,SE,SW,NW от нуля.\n'
    if (r/"branch-comparison.json").is_file():
        c=read("branch-comparison.json");sel,sl=c["selected"],c["supervised"];sc=c["scores"];iv=read("branch-independent-result.json")
        out+=f"""
## Отдельная физическая политика CT-v2

Новая сеть оценивает разность реальных возвратов между физической рекомендацией и базовым ходом. Выбор ограничен этими двумя разрешёнными командами. На скачках финиша fit термины имели вес 4, прочие примеры вес 1. До обучения новая политика воспроизвела CT00-open для всех ста маршрутов. На dev получены {sc["CT06s-before"]["success"]} финиша до обучения, {sc[sl]["success"]} после парных меток, {sc[sel]["success"]} после собственного CUDA RL. Открытый контроль тех же весов дал {sc["CT08-open"]["success"]} финишей. [Замороженные веса](runs/branch-frozen.pt) · [Манифест CT09](runs/CT09-handoff.json)

| Стадия | Финиш | Топливо | Поломка | Лимит | Выбрано советов / различных команд |
|---|---:|---:|---:|---:|---:|
"""
        for tag,z in sc.items():
            st=z["statuses"];out+=f'| {tag} | {z["success"]} | {st.get("EMPTY",0)} | {st.get("BROKEN",0)} | {st.get("LIMIT",0)} | {z["advice_used"]} / {z["eligible"]} |\n'
        out+="\n| Контроль | Приобретено | Потеряно | Изменён первый ход | Изменена последовательность |\n|---|---:|---:|---:|---:|\n"
        for v in c["paired"]:
            out+=f'| {v["control"]} | {len(v["gains"])} | {len(v["losses"])} | {len(v["changed_first"])} | {len(v["changed_commands"])} |\n'
        matched=c["paired"][-1]
        if matched["gains"] or matched["losses"]:
            out+="\nПри смене совета с открытого на условный приобретены "+(", ".join(matched["gains"]) or "0 карт")+". Потеряны "+(", ".join(matched["losses"]) or "0 карт")+".\n"
        out+="\n| Семейство, 10 карт | До | После меток | После RL | Open после RL |\n|---|---:|---:|---:|---:|\n"
        for f,b in sc["CT06s-before"]["families"].items():out+=f'| {f} | {b} | {sc[sl]["families"][f]} | {sc[sel]["families"][f]} | {sc["CT08-open"]["families"][f]} |\n'
        tr=c["train"];pilot=rows("CT07p-updates.jsonl")[0]
        out+=f"""
В новом RL выполнены {tr["pairs"]} пар целых T01. Стохастическая политика завершила {tr["sampled"]} поездок, её замороженный детерминированный контроль {tr["control"]}. В первой партии норма градиента возврата {dec(pilot["grad"])}, обнулённого {dec(pilot["zero"])}, максимальный сдвиг вероятности на одинаковых входах {dec(pilot["prob_delta"])}. Снимок {sel} имеет SHA-256 `{read("CT07-selected.json")["sha256"]}`. Независимый публичный повтор воспроизвёл {iv["matched"]}/100 полных маршрутов, {iv["commands"]} команд и счёт {iv["score"]}/100. [Пары dev](runs/branch-comparison.json) · [Независимый повтор]({iv["link"]}) · [Исходы CUDA-пилота](runs/CT07p-updates.jsonl)

Для каждого из трёх физических прогнозов зарегистрирован порог +1 финиш. Разность выбранного RL к before {sc[sel]["success"]-sc["CT06s-before"]["success"]:+d}, к supervised {sc[sel]["success"]-sc[sl]["success"]:+d}, к открытому контролю {sc[sel]["success"]-sc["CT08-open"]["success"]:+d}. Одна общая dev-сотня служила и для отбора снимков. Вывод относится к ограничительному двухходовому совету, зафиксированному распределению ожидаемых запасов и выбранному базовому продолжению.
"""
    (p/"native-branches-results.md").write_text(out,encoding="utf-8")
if __name__=="__main__":main()
