"""Сверка реально отработанных блоков с факторной сеткой и вложенными выборками."""
from itertools import product

from common import HERE, digest, event, lines, read, save


def verify_grid(configs):
    orders = ("adaptive", "mixed")
    rates = (.0003, .0001)
    expected = set(product(rates, (48, 96), (24576, 65536), (128, 512),
                           ((.5, .1), (1., .05)), orders))
    dqn = [c for c in configs if c["method"] == "dqn"]
    actual = {(c["lr"], c["batch"], c["capacity"], c["sync"],
               tuple(c["epsilon"]), c["schedule"]) for c in dqn}
    assert len(dqn) == len(actual) == 64 and actual == expected
    alternatives = [(c["method"], c["lr"], c["schedule"]) for c in configs if c["method"] != "dqn"]
    assert len(alternatives) == 16
    assert set(alternatives) == set(product(("q", "sarsa", "ppo", "reinforce"), rates, orders))
    assert len({c["id"] for c in configs}) == 80


def verify_completed_run(config, train, stageval, sizes, matrix_hash, bank_hash, gpu):
    base = HERE / "runs" / config["id"]
    phases = [(read(p), p.parent) for p in base.glob("s*-n*/registered.json")]
    phases.sort(key=lambda pair: (pair[0]["stage"], pair[0]["tier"]))
    previous_skills = {}
    steps = updates = 0
    measured = []
    for reg, folder in phases:
        stage, tier = reg["stage"], reg["tier"]
        assert reg["config"] == config and reg["gpu"] == gpu and reg["budget"] == 65536
        assert reg["matrix"] == matrix_hash and reg["bank"] == bank_hash
        if config["schedule"] == "mixed":
            assert stage == 0
            current = [name for s, ladder in enumerate(sizes, 1)
                       for name in train[s][:ladder[min(tier, len(ladder)-1)]]]
            assert len(current) == (110, 230, 484, 900)[tier]
        else:
            assert stage in train
            current = train[stage][:sizes[stage-1][tier]]
        review = [name for s in sorted(previous_skills) if s < stage for name in previous_skills[s]]
        assert current == reg["current"] and review == reg["review"], folder
        assert read(folder/"initial.json") == {"commands": steps, "updates": updates}, folder
        records = lines(folder/"train.jsonl")
        observed = {r["name"] for r in records}
        assert set(current) <= observed <= set(current + review), folder
        review_set = set(review)
        review_count = sum(r["name"] in review_set for r in records)
        if review:
            expected = 3*(len(records)//10) + sum(i < len(records)%10 for i in (2, 5, 8))
            assert review_count == expected, (folder, expected, review_count)
        stats = read(folder/"train-result.json")
        assert sum(len(r["commands"]) for r in records) == stats["commands"] >= reg["budget"]
        steps += stats["commands"]
        updates += stats["updates"]
        assert stats["all_updates"] == updates
        assessment = read(folder/"stage/registered.json")
        assert assessment["weights"] == stats["weights"] == digest(folder/"weights.pt")
        assert set(assessment["maps"]) == {r["name"] for r in stageval if not stage or r["stage"] == stage}
        measured.append(dict(block=reg["id"], train_maps=len(current), review_maps=len(review),
                             total_episodes=len(records), review_episodes=review_count))
        if stage:
            previous_skills[stage] = current
    return dict(blocks=measured, commands=steps, updates=updates)


def main():
    matrix_path = HERE/"matrix.json"
    bank_path = HERE/"data/manifest.json"
    matrix_hash, bank_hash = digest(matrix_path), digest(bank_path)
    reg = HERE/"sampling-audit-registration.json"
    if not reg.exists():
        save(reg, dict(code=digest(HERE/"audit_design.py"), matrix=matrix_hash, bank=bank_hash,
                       scope="Факторная сетка, ID выборок, счётчики между блоками, поездки повторения.",
                       method="Пересчёт по регистрациям и лентам полностью закрытых конфигураций на CPU."))
        event("C95-SAMPLING", "Регистрация сверки сетки и выборок",
              "Сопоставить декартово произведение параметров с манифестом, фактические ID и долю повторения с учебным протоколом.", reg)
    matrix, manifest = read(matrix_path), read(bank_path)
    assert bank_hash == matrix["bank"]
    assert tuple(manifest["stage_validation"]) == (16, 16, 18, 20, 20, 10)
    for name in ("train", "stage"):
        assert digest(HERE/"data"/(name+".jsonl")) == manifest["bank"][name]["sha256"]
    verify_grid(matrix["configs"])
    rows = lines(HERE/"data/train.jsonl")
    train = {s: [r["name"] for r in rows if r["stage"] == s] for s in range(1,7)}
    stageval = lines(HERE/"data/stage.jsonl")
    result = {}
    for c in matrix["configs"]:
        if (HERE/"runs"/c["id"]/"result.json").exists():
            result[c["id"]] = verify_completed_run(c, train, stageval, manifest["sizes"],
                                                   matrix_hash, bank_hash, matrix["cuda"])
    save(HERE/"sampling-audit.json", dict(matrix=matrix_hash, configs=result))
    print(f"{len(result)} closed configurations checked across {sum(len(r['blocks']) for r in result.values())} blocks")


if __name__ == "__main__":
    main()
