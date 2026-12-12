"""Влияние повторения ранее освоенных карт на забывание при адресном повторе ошибок."""
from unittest.mock import patch

import retry_course as retry
from night import key
from protocol import HERE, SEED, course, digest, read

OUT=HERE/"retention-course"
VARIANT="retry-retention"


class RetentionSchedule(retry.RetrySchedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        labels=read(retry.OUT/"candidates.json")["labels"]
        canonical={r["task_id"]:r for group in pools.values() for r in group}
        self.old_wins={canonical[k]["name"]:k for k,label in labels.items() if label=="greedy_success"}
        assert len(self.old_wins)==469

    def begin_block(self,cfg):
        if self.decision==cfg["selection_sha"]:
            return
        super().begin_block(cfg)
        # Three of the six targeted slots retain the control's recoverable-error deck.
        self.variant="retry-greedy"
        old=set(self.old_wins.values())
        lost=set()
        index=retry.BUDGETS.index(cfg["budget"])
        if index:
            previous=HERE/"runs"/key(cfg)/str(retry.BUDGETS[index-1])
            tape=read(previous/"train-720/rides.json")
            assert len(tape)==720 and len({r["name"] for r in tape})==720
            lost={self.old_wins[r["name"]] for r in tape if r["name"] in self.old_wins and r["status"]!="SUCCESS"}
        self.choices["lost-review"]=self.by_family(sorted(lost or old))
        self.choices["retained-review"]=self.by_family(sorted((old-lost) or old))
        self.decks={k:v for k,v in self.decks.items() if k[0] not in ("lost-review","retained-review")}
        for k in ("lost-review","retained-review"):
            self.family_decks.pop(k,None)

    def next(self):
        slot=self.i%10
        if slot in (3,4,5):
            self.i+=1
            return self.draw("retained-review" if slot==5 else "lost-review")
        return super().next()


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"group-update/complete.json").exists()
    check=read(OUT/"schedule-check.json")
    assert check["driver"]==digest(HERE/"retention_course.py")
    reg=dict(seed=SEED,origin="E-0102 GRPO",loss="unchanged GRPO",group=4,lr=.0001,T=.25,epochs=2,
             device="cuda",control="retry-greedy",budgets=retry.BUDGETS[:3],
             course="3 recoverable errors, 2 newly lost donor wins, 1 retained donor win, 2 background, 1 old skill, 1 exact retry per 10 groups",
             empty_lost="when no lost tasks are available, rehearse a prior donor win",
             source_train=digest(retry.FOLDER/"train.json"),donor_labels=digest(retry.OUT/"candidates.json"),
             code={f:digest(HERE/f) for f in ("retention_course.py","retry_course.py","night.py","objectives.py")},
             extension="if above donor 23 and matched targeted control, extend to 524288; repeat to best budget on seed+1")
    course.register(OUT/"registration.json",reg)
    bank=read(HERE/"train-pools.json")
    bank.update(read(retry.FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    labels=read(retry.OUT/"candidates.json")["labels"]
    tasks={tid:rows[tid] for tid in labels}
    assert len(tasks)==720 and all("train" in r["name"] for r in rows.values())
    def execute(seed,budget,variant,schedule):
        with patch.object(retry,"VARIANTS",(variant,)),patch.object(retry,"RetrySchedule",schedule):
            return retry.run_pair(seed,budget,bank,rows,tasks,labels)
    def compare(seed,budget):
        control=execute(seed,budget,"retry-greedy",retry.RetrySchedule)
        if (HERE/"verified-target.json").exists():
            return []
        study=execute(seed,budget,VARIANT,RetentionSchedule)
        if (HERE/"verified-target.json").exists():
            return []
        assert [r["budget"] for r in control]==[r["budget"] for r in study]
        return [dict(seed=seed,budget=s["budget"],dev=s[VARIANT],control=c["retry-greedy"]) for s,c in zip(study,control)]
    first=compare(SEED,retry.BUDGETS[2])
    if (HERE/"verified-target.json").exists():
        return
    second=[]
    if any(r["dev"]>max(23,r["control"]) for r in first):
        first=compare(SEED,retry.BUDGETS[-1])
        if (HERE/"verified-target.json").exists():
            return
        best=max((r for r in first if r["dev"]>max(23,r["control"])),key=lambda r:(r["dev"],-r["budget"]))
        second=compare(SEED+1,best["budget"])
    if not (HERE/"verified-target.json").exists():
        course.register(OUT/"complete.json",dict(first=first,second=second))


if __name__=="__main__":
    from retention_course import main as execute_main
    execute_main()
