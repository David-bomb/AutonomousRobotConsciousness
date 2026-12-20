"""Проверки очереди без градиентов, сбора поездок политики и запуска диспетчера."""
from collections import Counter
import pickle
from unittest.mock import patch

import service_stage as t
from service_stage_data import OUT, SIZES, bank, prepare
from service_stage_schedule import Lessons
from service_stage_metrics import branch_report
from protocol import HERE, course, digest, read
from retry_course import RetrySchedule
from review_revision import archived_files
from runtime import passed


def first_decision(pool):
    row=next(x for x in pool["4"] if x["name"]=="c95-train-s4-001")
    ride=course.CourseRide(row)
    for action in "111000222"+"1"*20:
        ride.step(int(action))
    tape=ride.record()
    assert tape["success"] and tape["services"]=="F" and tape["steps"]==29
    fields=("reached","decisions","first_turn","turned")
    # Prefixes isolate the counter. Only the complete ride is a simulator outcome.
    cases=[(tape["commands"],(1,1,1,1)),("11",(0,0,0,0)),("111",(1,0,0,0)),
           ("111130",(1,1,0,1)),("11120",(1,1,0,1)),("111020",(1,1,1,1))]
    for actions,expected in cases:
        out=branch_report([row],{row["name"]:dict(tape,commands=actions)})
        assert tuple(out.get(k,0) for k in fields)==expected, (actions,out)
    return dict(training_example=tape,fields=fields,cases=cases)


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    data, held = prepare()
    assert data==read(OUT/"data.json") and held==read(OUT/"probes.json")
    spec = archived_files(t.RELEASE/"registration.json",t.registration())
    pool = bank()
    tasks = {x["task_id"]:x for group in pool.values() for x in group}
    assert not {x["task_id"] for group in held.values() for x in group} & tasks.keys()
    for name in t.DESIGN["donors"]:
        folder = HERE/t.DESIGN["donors"][name]
        report = t.skills(read(folder/"stage/rides.json"))
        assert sum(g["qualified"] for g in report["groups"].values())==sum(read(folder/"summary.json")["skills"][3:5])
    prior=read(OUT/"registration.json")
    assert digest(OUT/"registration.json")==read(OUT/"admission.json")["registration"]
    changed={k for k,v in prior["files"].items() if spec["files"][k]!=v}
    assert changed=={"service_stage.py","service_stage_metrics.py","service_stage_check.py"}
    assert dict(spec,files=prior["files"])==prior and set(spec["files"])==set(prior["files"])
    for name in changed:
        assert digest(OUT/"first-turn-v1"/(name+".orig"))==prior["files"][name]
    t.RELEASE.mkdir(exist_ok=True)
    course.register(t.RELEASE/"registration.json",spec)
    pilot = t.DESIGN["screen"]
    arms = [t.DESIGN["baseline"],*t.DESIGN["variants"]]
    keys = set()
    for info in (pilot,*t.DESIGN["pairs"]):
        donor = info[0]
        if donor in t.DESIGN["donors"]:
            t.resolve(donor)
        for arm in arms:
            cfg = t.config(info,arm,4096,t.initial(arm),spec["donors"].get(donor,donor))
            key = t.night.key(cfg)
            assert key not in keys
            keys.add(key)
            assert cfg["starts_per_batch"]==(16 if info[2]==4 else 1)
    seed = pilot[-1]
    normal = RetrySchedule(pool,seed)
    schedule = {a:Lessons(pool,seed) for a in arms}
    counts = Counter()
    for stage in SIZES:
        for size in SIZES[stage]:
            for a,s in schedule.items():
                state = (stage,size) if a!="ordinary" else ("mixed",0)
                c = t.config(pilot,a,4096,state,spec["donors"][pilot[0]])
                s.begin_block(c)
                if a=="ordinary":
                    normal.begin_block(c)
            a,b = schedule["staged"],schedule["shuffled"]
            assert Counter(a.cycle())==Counter(b.cycle())
            for arm,s in schedule.items():
                cfg = t.config(pilot,arm,16384,s.mode[1:],spec["donors"][pilot[0]])
                reviews = 0
                for i in range(100):
                    if i==47:
                        clone = pickle.loads(pickle.dumps(s))
                        clone.begin_block(cfg)
                    x,k = s.next()
                    assert x in tasks and "train" in tasks[x]["name"]
                    if i>=47:
                        assert (x,k)==clone.next()
                    if arm=="ordinary":
                        assert (x,k)==normal.next()
                    elif k.startswith("review-"):
                        assert tasks[x]["stage"] in (1,2,3)
                        reviews += 1
                    else:
                        assert x in s.allowed
                        if stage=="4" and arm=="required":
                            assert tasks[x]["required"]
                    if i%2==0:
                        s.weak.add(x)
                        if i>=47:
                            clone.weak.add(x)
                        if arm=="ordinary":
                            normal.weak.add(x)
                    counts[k] += 1
                assert reviews == (30 if arm=="rehearsal" else 0)
    assert counts["retry"]>0
    grades = [{"group":g,"qualified":j<4} for g in range(4) for j in range(5)]
    for stage in [4,5]:
        assert not passed(stage,grades)
        grades[4]["qualified"]=True
        assert passed(stage,grades)
        grades[9]["qualified"]=True
        grades[10]["qualified"]=False
        assert not passed(stage,grades)
        grades[4]["qualified"]=grades[9]["qualified"]=False
        grades[10]["qualified"]=True
    def fake(info,arm,b,state,pool,rows):
        return dict(config={"size":state[1],"lesson":state[0]},metrics={"gates":{"4":False,"5":False}})
    # Simulate both states of the stop marker without touching the real target.
    with patch.object(t,"TARGET") as target, patch.object(t,"run_point") as run:
        target.exists.return_value=True
        assert t.compare(pilot,arms,None,None) is None
        run.assert_not_called()
        target.exists.return_value=False
        run.side_effect=fake
        result = t.compare(pilot,arms,None,None,extra=True)
        assert [x["config"]["size"] for x in result["expand"]]==[20,40,80,160]
        assert len(result["staged"])==4
        run.reset_mock(side_effect=True)
        run.return_value=None
        assert t.compare(pilot,arms,None,None) is None and run.call_count==1
    assert t.advance("staged",("4",20),{"4":True,"5":False})==("5",20)
    assert t.advance("expand",("5",180),{"4":True,"5":True})==("mixed",0)
    assert t.advance("expand",("5",40),{"4":False,"5":True})==("4",20)
    report = dict(registration=digest(t.RELEASE/"registration.json"),training=False,draws=sum(counts.values()),
        by_type=dict(counts),paired_rehearsal=0.3,pilot=len(arms),pairs=len(t.DESIGN["pairs"]),
        distinct_possible_branch_keys=len(keys),donors_verified=list(spec["donors"]),pending_nominees=["safe","hard"],
        old_tapes_checked=6,verified_sizes=SIZES,ordinary_matches_reference=True,checkpoint_restore=True,
        identical_cycle_multisets=True,stop_after_target=True)
    assert dict(report,registration=digest(OUT/"registration.json"))==read(OUT/"check.json")
    report["first_decision"]=first_decision(pool)
    course.register(t.RELEASE/"check.json",report)
    course.register(t.RELEASE/"admission.json",dict(original=digest(OUT/"admission.json"),
        registration=report["registration"],check=digest(t.RELEASE/"check.json"),changed=sorted(changed),
        date="2026-12-13",reason="Count the first command at a junction separately from arrival. No selection change."))
    print("Service schedule checked",report["draws"],"draws,",report["pairs"],"pairs",flush=True)
