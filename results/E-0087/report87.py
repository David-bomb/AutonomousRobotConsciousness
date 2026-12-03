"""Report only registered stages, after frozen dev traces have been written."""
from collections import Counter
import json
import numpy as np
from common87 import HERE,RUN,read,rows,sha,write


def main():
    H=read(RUN/"F87-H/result.json")
    E=read(RUN/"F87-E/result.json")
    P=read(RUN/"F87-P/result.json")
    RP=read(RUN/"F87-RP/result.json")
    RT=read(RUN/"F87-RT/result.json")
    arms={a:read(RUN/("F87-"+a)/"result.json") for a in ("A","B")}
    assert arms["A"]["batches"]==arms["B"]["batches"] and arms["A"]["completed"]==arms["B"]["completed"]
    all_scores={k:v["all"] for k,v in H["summary"].items()}
    dims=Counter(tuple(r["shape"]) for r in rows(RUN/"F87-D/maps.jsonl"))
    batches={}
    for arm in arms:
        nums=np.array([v["denominators"] for v in rows(RUN/f"F87-{arm}/updates.jsonl")])
        batches[arm]=dict(empty_beacons=int((nums[:,:,0]==0).sum()),empty_ordinary=int((nums[:,:,1]==0).sum()),
                          beacons=int(nums[:,:,0].sum()),ordinary=int(nums[:,:,1].sum()))
    assert batches["A"]==batches["B"]
    audit=dict(sizes={f"{h}x{w}":n for (h,w),n in sorted(dims.items())},loss_denominators=batches)
    write(HERE/"training-audit.json",audit)
    p=H["paired"]["beacons"]
    out=["# E87. Итог полей первых ходов","",
         f'На 200 отложенных T01 средняя разность плотной и адресной головы на настоящих маяках составила {100*p["mean"]:+.2f} п.п. Парный 95% интервал по картам [{100*p["interval"][0]:+.2f}, {100*p["interval"][1]:+.2f}] п.п. Зарегистрированный прогноз +2 п.п. {"достигнут" if p["mean"]>=.02 else "не достигнут"}.','',
         "## Геометрия на отложенных учебных картах","",
         "| Концы пути | Карт | Исходная | Только маяки A | Плотная B | B−A, п.п. |",
         "|---|---:|---:|---:|---:|---:|"]
    for k,title in (("beacons","Все маяки"),("B","Финиш"),("F","Заправки"),("R","Ремонты"),
                 ("seen_beacon","Маяк ранее попал в окно"),("unseen_beacon","Маяк ещё не попадал в окно"),
                 ("ordinary","Обычные клетки"),("all","Все достижимые"),("single","Один оптимальный ход"),
                 ("multiple","Несколько оптимальных ходов"),("physical","Физический ход из смеси адресов")):
        vals=[100*all_scores[tag][k]["mean"] for tag in ("init","A","B")]
        out.append(f'| {title} | {all_scores["B"][k]["n"]} | {vals[0]:.2f}% | {vals[1]:.2f}% | {vals[2]:.2f}% | {vals[2]-vals[1]:+.2f} |')
    out+=["",f'Потерянная исходная масса недостижимых и нулевых адресов {100*all_scores["B"]["lost_mass"]["mean"]:.3f}%. У {p["improved"]} карт оценка маяков выросла, у {p["worse"]} снизилась. Истинная смесь делит вес каждого адреса поровну между его кратчайшими первыми ходами. Видимость определена по координатам всех окон до кадра. [Метрики и парные интервалы](runs/F87-H/result.json).',"",
          "## Физические поездки E18-dev","","| Вариант | Финиш | Топливо | Поломка | Лимит | Ходы |","|---|---:|---:|---:|---:|---:|"]
    for tag in ("init","A","B","RL"):
        v=E["variants"][tag]
        out.append(f'| {tag} | {v["success"]} | {v["status"].get("EMPTY",0)} | {v["status"].get("BROKEN",0)} | {v["status"].get("LIMIT",0)} | {v["steps"]} |')
    out+=["","| Семейство | Исходная | A | B | После RL |","|---|---:|---:|---:|---:|"]
    for fam in sorted(E["variants"]["B"]["families"]):
        scores=[str(E["variants"][tag]["families"][fam]) for tag in ("init","A","B","RL")]
        out.append("| "+fam+" | "+" | ".join(scores)+" |")
    for tag,r in E["paired"].items():
        out+=["",f'Сравнение {tag}. Число приобретённых финишей — {len(r["gains"])}, потерянных — {len(r["losses"])}, изменившихся лент — {r["different_tapes"]}.']
    out+=["","[Все парные исходы с именами](runs/F87-E/result.json).","","## Контроли и воспроизведение","",
         f'Пилот CUDA использовал {P["peak"]/2**20:.0f} MiB. По его правилу в fit вошли {P["maps"]} карт. На каждый из двух рукавов пришлось {P["updates"]} одинаковых обновлений по восьми картам. SHA батчей {arms["A"]["batches"]}. На A ушло {arms["A"]["seconds"]:.1f} с, на B {arms["B"]["seconds"]:.1f} с. Поля сохранили исходный размер. [Размеры и знаменатели](training-audit.json).','',
         f'Физический RL начался от B. Пилот дал {RP["finishes"]}/{RP["n"]} финишей при сэмплировании ({RP["steps"]} шагов), продолжение {RT["finishes"]}/{RT["n"]} ({RT["steps"]} шагов). Максимум резерва {max(RP["peak"],RT["peak"])/2**20:.0f} MiB. В первом обновлении отдельно измерена норма градиента возврата до прибавления энтропии. [Первое обновление](runs/F87-RP/updates.jsonl) · [Продолжение](runs/F87-RT/result.json).','',
         f'Последний RL-снимок был назначен кандидатом до оценивания. SHA-256 {RT["sha"]}. [Передача проверяющему D](handoff.json) · [Команды](reproduce.md) · [Исходный протокол](protocol.md).']
    suffix=read(RUN/"F87-X/result.json")
    a,b,rl=(E["variants"][k]["success"] for k in ("A","B","RL"))
    out+=["","## Интерпретация","",
          f'На dev адресная разметка дала {a} финишей, плотная — {b}. Прогноз минимум двух дополнительных финишей {"выполнен" if b-a>=2 else "не выполнен"}. Собственный физический RL изменил счёт на {rl-b:+d}.',
          "",f'У последней политики из {suffix["RL"]["failures"]} поражений {suffix["RL"]["repeated_suffix"]} заканчиваются тройным повтором замкнутого фрагмента длиной 2–8 команд. Топливо закончилось без единой заправки на {suffix["RL"]["empty_without_refuel"]} картах, поломка до первого ремонта наблюдалась на {suffix["RL"]["broken_without_repair"]}. Такие записи описывают последние команды. Чтобы установить спасаемость конкретного эпизода, нужен отдельный опыт с вмешательством. [Разбор по картам](runs/F87-X/result.json).',
          "",'У одних и тех же 80 архивных кадров проверяющий получил точное совпадение адресных весов при шести потоках CPU, а при одном потоке 12 кадров превысили исходный допуск 1e-7, максимум 4,18e-7. Во всех случаях сохранились поддержка и наиболее вероятный адрес. Геометрические метки и видимость совпали по всем проверенным 49 780 клеткам. Вывод для dev зафиксирован при одном потоке. [Независимая сверка](verifier/V87-DATA-R1.json).']
    out+=["","При независимой реконструкции физических вероятностей до шага CPU и CUDA разошлись максимум на 2,08e-5. Четыре компоненты превысили заданный допуск 1e-5. CPU воспроизвёл сохранённую выборочную политику с отклонением до 9,77e-8. В контрольном расчёте на одной CPU-копии физические вероятности после обновления с возвратом и после обновления только по энтропии различались на 0,00498. Независимая полная норма градиента возврата 0,55676. [Исходное расхождение](verifier/V87-PG-incomplete.md) · [Повторная проверка вклада возврата](verifier/V87-PG-R1.json)."]
    verdict=HERE/"evaluation/F87-V/verdict.json"
    if verdict.exists():
        repeat=read(verdict)
        t=repeat["totals"]
        assert repeat["exact"] and repeat["hashes_unchanged"] and t["maps"]==100 and t["success"]==rl
        out+=["",f'Проверяющий D независимо воспроизвёл {t["success"]}/100 и все {t["commands"]} команд на E18-dev. Совпали услуги, включая {t["refuels"]} заправок и {t["repairs"]} ремонтов, а также все причины завершения и хеши входов. [Независимый вердикт F87-V](evaluation/F87-V/verdict.json).']
    (HERE/"results.md").write_text("\n".join(out)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
