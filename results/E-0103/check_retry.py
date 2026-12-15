"""Контроль выбора только обучающих случаев и идентичности продолжения из checkpoint."""
from collections import Counter
import pickle
from retry_course import FOLDER, HERE, OUT, SEED, VARIANTS, RetrySchedule, course, digest, read

def main():
    labels=read(OUT/"candidates.json")["labels"]
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    eligible={k for k,v in labels.items() if v in ("sample_025","only_050")}
    assert len(eligible)==122 and len(labels)==720
    manifest=OUT/"decisions/sampler-check.json"
    course.register(manifest,dict(eligible=sorted(eligible)))
    test={}
    for variant in VARIANTS:
        cfg=dict(course=variant,selection_file=manifest.name,selection_sha=digest(manifest))
        s=RetrySchedule(bank,SEED)
        s.begin_block(cfg)
        counts=Counter()
        for i in range(3000):
            task,label=s.next()
            counts[label]+=1
            if label=="targeted":
                assert task in eligible
            if label in ("targeted","background"):
                assert task in labels
            if i%4==0:
                s.weak.add(task)
        restored=pickle.loads(pickle.dumps(s))
        restored.begin_block(cfg)
        assert [restored.next() for _ in range(200)]==[s.next() for _ in range(200)]
        assert counts["targeted"]==(1800 if variant=="retry-greedy" else 0)
        assert counts["retry"]==300
        test[variant]=counts
    course.register(OUT/"schedule-check.json",dict(source=digest(HERE/"retry_course.py"),eligible=len(eligible),
                                                   checked_draws=3000,resume=200,counts=test))
    print(test,flush=True)

if __name__=="__main__":
    main()
