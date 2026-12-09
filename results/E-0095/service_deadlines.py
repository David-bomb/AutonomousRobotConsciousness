"""Запас команд до первого обязательного обслуживания на карте банка."""
from collections import Counter

from common import HERE, digest, event, lines, save
from maze.environment import Environment
from maze.levels import Level


def main():
    result = HERE/"service-deadlines.json"
    if result.exists():
        return
    registration = HERE/"service-deadlines-registration.json"
    if not registration.exists():
        save(registration, dict(bank=digest(HERE/"data/manifest.json"), code=digest(HERE/"service_deadlines.py"),
                                method="Вычесть кратчайшее штатное расстояние A→F/R из номера команды исчерпания исходного запаса.",
                                scope="Первый обязательный сервис в train и этапной валидации навыков 4 и 5. Статический расчёт на CPU."))
        event("C95-SLACK", "Регистрация проверки стартовых ресурсов",
              "Измерить, сколько дополнительных команд допускает карта до первого обязательного сервиса.", registration)
    rows = []
    counts = Counter()
    for split in ("train", "stage"):
        for r in lines(HERE/"data"/(split+".jsonl")):
            if r["stage"] not in (4, 5) or not r["required"]:
                continue
            level = Level.parse("\n".join([r["name"], f"{r['fuel']} {r['health']}", *r["grid"]]))
            obs = Environment(level).view
            first = r["required"][0]
            distance = obs.fuel_distance if first == "F" else obs.repair_distance
            deadline = r["fuel"] if first == "F" else 2*r["health"]
            slack = deadline - distance
            assert slack >= 0
            rows.append(dict(name=r["name"], split=split, stage=r["stage"], first=first,
                             distance=distance, deadline=deadline, extra_commands=slack))
            counts[(split, first, slack)] += 1
    save(result, dict(registration=digest(registration), maps=rows,
                      counts=[dict(split=s, first=f, extra_commands=t, maps=n) for (s,f,t),n in sorted(counts.items())]))
    event("C95-SLACK", "Проверка стартовых ресурсов",
          f"Сверены {len(rows)} карт. Запас до первого обязательного сервиса от {min(r['extra_commands'] for r in rows)} "
          f"до {max(r['extra_commands'] for r in rows)} дополнительных команд.", result)


if __name__ == "__main__":
    main()
