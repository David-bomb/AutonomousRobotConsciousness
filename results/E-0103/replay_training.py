"""Повтор начала ветвей от исходного состояния RNG и весов, включая реальные шаги Adam."""
import json
from protocol import HERE, METHODS, SEED, Schedule, digest, read, save
from measure import initialize
from night import collect
from objectives import accepted, advantages, fit


def check():
    pools=read(HERE/"train-pools.json")
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    result={}
    for method in METHODS:
        root=HERE/"runs"/f"{method}-g16-grpo-s{SEED}"
        learner=initialize("grpo",SEED)
        deck=Schedule(pools,SEED)
        history={}
        actions=0
        with (root/"groups.jsonl").open(encoding="utf-8") as tape:
            for i in range(4):
                saved=json.loads(tape.readline())
                key,kind=deck.next()
                assert key==saved["task"] and kind==saved["kind"]
                paths,records=collect(learner,rows[key],16)
                assert json.loads(json.dumps(records))==saved["rides"]
                actions+=sum(len(p) for p in paths)
                if not all(r["success"] for r in records):
                    deck.weak.add(key)
                if accepted(method,records):
                    a=advantages([r["actual_return"] for r in records],method,key,history)
                    fit(learner,paths,a,method)
                assert learner.updates==saved["updates"] and actions==saved["commands"]
        result[method]=dict(groups=4,commands=actions,updates=learner.updates)
    save(HERE/"training-replay.json",dict(origin="grpo",seed=SEED,objectives=digest(HERE/"objectives.py"),results=result))
    print(result,flush=True)


if __name__=="__main__":
    check()
