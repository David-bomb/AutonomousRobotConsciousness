"""Где возникает терминальная награда на полной смешанной выборке."""
import argparse
from collections import defaultdict
from statistics import median

from common import HERE, digest, event, lines, read, save


def describe(train, stage):
    wins = [r for r in train if r["status"] == "SUCCESS"]
    counts = [sum(r["status"] == "SUCCESS" for r in rows) for rows in stage]
    return dict(train_rides=len(train), train_maps=len({r["name"] for r in train}),
                train_finishes=len(wins), train_finish_maps=len({r["name"] for r in wins}),
                median_finish_penalty=median(r["penalty"] for r in wins) if wins else None,
                capped_finishes=sum(r["penalty"] >= .15 for r in wins),
                stage_maps_per_policy=len(stage[0]), stage_rides=sum(map(len, stage)),
                stage_finishes=sum(counts), stage_finishes_per_policy=counts)


def summarize_cohort(configs, trainbank, stagebank):
    training = defaultdict(list)
    validation = defaultdict(list)
    for cfg in configs:
        folder = HERE/"runs"/cfg["id"]/"s0-n900"
        train = lines(folder/"train.jsonl")
        val = lines(folder/"stage/rides.jsonl")
        assert {r["name"] for r in train} == set(trainbank)
        assert len(val) == len(stagebank) == 100 and {r["name"] for r in val} == set(stagebank)
        per_model = defaultdict(list)
        for records, bank, dest in ((train, trainbank, training), (val, stagebank, per_model)):
            for ride in records:
                row = bank[ride["name"]]
                skill = row["stage"]
                assert ride["stage"] == skill
                assert (ride["actual_return"] > 0) == (ride["status"] == "SUCCESS")
                dest[f"skill-{skill}"].append(ride)
                if skill in (4, 5):
                    dest[f"skill-{skill}-requires-{row['required'] or 'none'}"].append(ride)
        assert set(per_model) == set(training)
        for label, records in per_model.items():
            validation[label].append(records)
    return dict(configs=[c["id"] for c in configs],
                groups={k: describe(training[k], validation[k]) for k in sorted(training)})


def main(through):
    matrix = read(HERE/"matrix.json")
    assert 1 <= through <= len(matrix["configs"])
    configs = matrix["configs"][:through]
    assert all((HERE/"runs"/c["id"]/"result.json").is_file() for c in configs)
    out = HERE/f"reward-by-skill-{through:03d}.json"
    reg = HERE/f"reward-by-skill-{through:03d}-registration.json"
    if out.exists():
        return
    if not reg.exists():
        save(reg, dict(code=digest(HERE/"reward_by_skill.py"), matrix=digest(HERE/"matrix.json"),
                       bank=digest(HERE/"data/manifest.json"), device="CPU", through=through,
                       scope="Только конечный размер 900 в закрытых смешанных конфигурациях.",
                       method="По навыку и обязательному сервису: финиши, знаменатели, штраф среди финишей и потолок. "
                              "Отдельно финиши тех же весов по навыку на фиксированных этапных картах."))
        event(f"C95-REWARD-{through:03d}", "Регистрация разбора награды по навыкам",
              "Разложить ненулевые возвраты по шести навыкам и требованиям к сервису. Используются сохранённые поездки.", reg)
    trainbank = {r["name"]: r for r in lines(HERE/"data/train.jsonl")}
    stagebank = {r["name"]: r for r in lines(HERE/"data/stage.jsonl")}
    cohorts = defaultdict(list)
    for cfg in configs:
        if cfg["schedule"] == "mixed":
            cohorts[f"{cfg['method']}-lr{cfg['lr']}"].append(cfg)
    summaries = {key: summarize_cohort(group, trainbank, stagebank) for key, group in cohorts.items()}
    save(out, dict(registration=digest(reg), cohorts=summaries))
    count = sum(map(len, cohorts.values()))
    event(f"C95-REWARD-{through:03d}", "Разбор награды по навыкам завершён",
          f"Сверены учебные и этапные поездки {count} смешанных политик на полном размере. Покартные повторы учтены в знаменателях.", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, required=True)
    main(parser.parse_args().through)
