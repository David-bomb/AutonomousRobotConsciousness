"""Проверка вложенных наборов, удержания навыков и восстановления расписания до обучения."""
from collections import Counter
import pickle
from frontier import BANDS, FOLDER, NAMES, FamilySchedule, decision
from protocol import HERE, SEED, course, digest, read

def main():
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    probe=read(FOLDER/"probe.json")
    known={r["task_id"] for pool in bank.values() for r in pool}
    withheld={r["task_id"] for pool in probe.values() for r in pool}
    assert known.isdisjoint(withheld)
    assert all(len({row["geometry"] for band in BANDS for row in probe[band] if row["family"]==f})==4
               for f in {r["family"] for r in probe["d2"]})
    rates={band:{"rate":.8} for band in BANDS}
    rates["d8"]["rate"]=.74
    assert decision(rates)==(2,1) and decision(rates,(2,1))==(2,5)
    rates["d8"]["rate"]=.75
    assert decision(rates,(2,5))==(3,1)
    rates["d4"]["rate"]=.59
    assert decision(rates,(3,20))==(1,20)
    stats={}
    for variant in NAMES:
        s=FamilySchedule(bank,SEED)
        s.begin_block(dict(course=variant,level=2,per_family=1 if variant==NAMES[1] else 96))
        counts=Counter()
        sampled=set()
        for i in range(1800):
            key,label=s.next()
            assert key in known and key not in withheld
            counts[label]+=1
            if label=="d8":
                sampled.add(key)
            if i%3==0:
                s.weak.add(key)
        expected=pickle.loads(pickle.dumps(s))
        assert [s.next() for _ in range(100)]==[expected.next() for _ in range(100)]
        if variant==NAMES[1]:
            assert len(sampled)==10
        stats[variant]=dict(draws=1800,by_kind=counts,d8_distinct=len(sampled),checkpoint_verified=True)
    course.register(FOLDER/"schedule-check.json",dict(stats=stats,implementation=digest(HERE/"frontier.py"),
                    train_probe_disjoint=True,threshold_boundaries=True))
    print(stats,flush=True)

if __name__=="__main__":
    main()
