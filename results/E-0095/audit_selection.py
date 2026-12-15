"""Пересчитать отбор по финишам и точной доле столкновений на dev."""
from fractions import Fraction

from common import DEV, HERE, digest, event, lines, read, save


def main():
    reg = HERE/"selection-audit-registration.json"
    if not reg.exists():
        save(reg, dict(code=digest(HERE/"audit_selection.py"), matrix=digest(HERE/"matrix.json"),
                       dev=digest(DEV), scope="Только завершённые ленты dev и регистрации номинаций.",
                       method="Ранжировать по финишам, отношению общего числа столкновений к числу команд и ID."))
        event("C95-SELECT-CHECK", "Регистрация сверки отбора",
              "Пересчитать долю столкновений каждого кандидата по его 100 лентам dev и сверить выбор после закрытия блока.", reg)
    dev_names = {r["name"] for r in lines(DEV)}
    assert len(dev_names) == 100
    configs = read(HERE/"matrix.json")["configs"]
    scores = {}
    nominations = {}
    for group in dict.fromkeys(c["block"] for c in configs):
        complete = True
        ranking = []
        for cfg in [c for c in configs if c["block"] == group]:
            rid = cfg["id"]
            folder = HERE/"runs"/rid
            if not (folder/"result.json").exists():
                complete = False
                continue
            result = read(folder/"result.json")
            if not result["eligible"]:
                continue
            evidence = folder/"dev/rides.jsonl"
            dev = lines(evidence)
            assert len(dev) == 100 and {r["name"] for r in dev} == dev_names
            wins = sum(r["status"] == "SUCCESS" for r in dev)
            bumps = sum(r["bumps"] for r in dev)
            commands = sum(len(r["commands"]) for r in dev)
            fraction = Fraction(bumps, commands)
            weights = digest(HERE/result["weights"])
            assert weights == result["sha256"] == read(folder/"dev/registered.json")["weights"]
            summary = read(folder/"dev/result.json")
            assert summary["hash_weights"] == weights and summary["hash_rides"] == digest(evidence)
            assert result["score"] == wins and result["collisions"] == float(fraction), rid
            ranking.append((-wins, fraction, rid, weights))
            scores[rid] = dict(finishes=wins, bumps=bumps, commands=commands, frozen_sha256=weights)
        if complete and ranking:
            _, _, rid, sha = min(ranking)
            nomination = HERE/"official"/sha/"nomination.json"
            if nomination.exists():
                actual = read(nomination)
                assert actual["candidate"]["sha256"] == sha
                if actual["block"] == group:
                    assert actual["candidate"]["id"] == rid
                    assert {r["id"] for r in actual["eligible"]} == {item[2] for item in ranking}
                nominations[group] = rid
            elif (HERE/"terminal.json").exists():
                raise ValueError(f"Нет регистрации выбранного по dev кандидата {rid}")
    save(HERE/"selection-audit.json", dict(checked_candidates=scores, verified_nominations=nominations))
    print(f"{len(scores)} eligible dev results and {len(nominations)} nominations checked")


if __name__ == "__main__":
    main()
