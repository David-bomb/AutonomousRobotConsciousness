"""Отдельная открытая валидация, используемая один раз после выбора весов."""
import random
import sys
from open_stage import BASE, HERE, E99, create_map, digest, evalsets, previous, read, save


def register():
    sets = evalsets()
    sets["fresh100"] = read(E99/"fresh-val.json")
    seen = {tuple(r["grid"]) for rows in sets.values() for r in rows}
    seen.update(tuple(r["grid"]) for r in read(HERE/"training-bank.json"))
    confirmation = []
    for tier, count in ((1,32),(2,32),(3,36)):
        rng = random.Random(100800+tier)
        shapes = sorted(set(map(previous.shape, sets[f"p{tier}"])))
        for i in range(count):
            while True:
                w,h = rng.choice(shapes)
                if rng.randrange(2):
                    w,h = h,w
                r = create_map(tier,i,"confirm-e100",rng,w,h)
                grid = tuple(r["grid"])
                if grid not in seen:
                    break
            seen.add(grid)
            confirmation.append(r)
    previous.checked_save(HERE/"confirmation-bank.json",confirmation)
    previous.checked_save(HERE/"confirmation-plan.json",dict(seed_base=100800,
        bank=digest(HERE/"confirmation-bank.json"),count=len(confirmation),
        once="one frozen candidate after passing; additional open validation; no updates or selection"))


def confirm(weights):
    maps = read(HERE/"confirmation-bank.json")
    assert digest(HERE/"confirmation-bank.json") == read(HERE/"confirmation-plan.json")["bank"]
    sets = evalsets()
    sets["fresh100"] = read(E99/"fresh-val.json")
    for t in (1,2,3):
        sets[f"confirm-p{t}"] = [r for r in maps if r["tier"] == t]
    previous.checked_save(HERE/"candidate.json",dict(weights=weights.relative_to(HERE).as_posix(),sha256=digest(weights)))
    scores = previous.evaluate(previous.probe.network(weights),sets,HERE/"confirmed")
    for t in (1,2,3):
        key=f"p{t}"
        assert scores[key]["qualified"] == 16
        assert read(HERE/f"confirmed/{key}.json")==read(weights.parent/f"stage/{key}.json")
    print({k:(v["finishes"],v["qualified"],v["exact"]) for k,v in scores.items()})


if __name__=="__main__":
    if sys.argv[1:]==["register"]:
        register()
    elif len(sys.argv)==3 and sys.argv[1]=="confirm":
        confirm(HERE/sys.argv[2]/"weights.pt")
    else:
        raise SystemExit("register | confirm BLOCK")
