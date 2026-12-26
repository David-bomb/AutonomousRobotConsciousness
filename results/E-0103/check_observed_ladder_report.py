"""Проверить общий аудит на реальных поездках новой учебной выборки в изолированном каталоге."""
import json
from review_revision import check_report
from pathlib import Path
import tempfile
from unittest.mock import patch
from check_detour_report import write
import family_report as reporter
from observed_ladder_course import BANDS,OUT
from protocol import HERE,course,digest,read
import verify_series as verifier


def main():
    key=digest(OUT/"train.json")
    matched=read(OUT/"matched-parents.json")
    previous=read(OUT/"previous-readers/hashes.json")
    for k,h in previous.items(): assert digest(OUT/"previous-readers"/k)==h
    dataset=read(OUT/"train.json")
    for load in (reporter.observed_ladder_tasks,verifier.observed_ladder_tasks):
        assert load(key)=={"ladder-"+k:v for k,v in dataset.items()}
        try: load("0"*64)
        except AssertionError: pass
        else: raise ValueError("Invalid training dataset digest accepted")
    levels={b:[] for b in BANDS}
    checks={}
    for t,p in matched["train"].items():
        src=read(OUT/"train/cases"/(t+".json"))["levels"][:len(BANDS)]
        for i,v in enumerate(src):
            row=v["row"]
            assert row["task_id"]==p["tasks"][i] and row in dataset[str(v["band"])]
            for ride in (v["greedy"],v["witness"]):
                env=course.CourseRide(row)
                for j,a in enumerate(ride["commands"],1): assert env.step(int(a))[1]==(j==ride["steps"])
                assert env.record()==ride
            levels[v["band"]].append((row,v["greedy"]))
    source=HERE/"runs/grpo-g4-orientation37-standard-s95002-elite-transfer/4096"
    base=read(source/"summary.json")
    groups=[]
    commands=0
    for b,entries in levels.items():
        pos=[v for v in entries if v[1]["success"]]
        neg=[v for v in entries if not v[1]["success"]]
        for row,ride in pos[:2]+neg[:2]:
            commands+=ride["steps"]
            groups.append(dict(group=len(groups)+1,task=row["task_id"],kind="ladder-"+str(b),rides=[ride],
                               wins=int(ride["success"]),varying=False,accepted=True,commands=commands,updates=0))
        checks[b]=dict(maps=len(entries),won=len(pos),both_physical_tapes_per_map=True)
    assert len(groups)==20
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/"actual-tapes"
        folder=root/str(commands)
        cfg=dict(base["config"],observed_ladder_bank=key,course="observed-ladder-qa",group=1,budget=commands)
        write(folder/"summary.json",dict(base,config=cfg,commands=commands,groups=len(groups),updates=0))
        (folder/"weights.pt").write_bytes((source/"weights.pt").read_bytes())
        for split in ("dev","stage"):
            for k in ("rides.json","plan.json"): write(folder/split/k,read(source/split/k))
        (root/"groups.jsonl").write_text("".join(json.dumps(g)+"\n" for g in groups),encoding="utf-8")
        audit=reporter.audit(folder)
        assert audit["distinct_tasks"]==20 and audit["train"]["wins"]==10
        scan=Path.glob
        def located(path,pattern,*args,**kw):
            if path==HERE/"runs" and pattern=="*/*/summary.json": return iter([folder/"summary.json"])
            return scan(path,pattern,*args,**kw)
        def capture(path,value):
            assert path==HERE/"observed-ladder-qa-verification.json"
            write(Path(tmp)/"audit.json",value)
        with patch.object(Path,"glob",located),patch.object(verifier.course,"register",capture):
            verifier.verify("observed-ladder-qa")
        proof=read(Path(tmp)/"audit.json")
        assert proof["unique_training_cost"]==dict(commands=commands,rides=20,updates=0) and proof["confirmed_by_tapes"]==base["dev"]
    assert reporter.audit(source)==read(source/"tape-audit.json")
    check_report(OUT/"report-check.json",dict(driver=digest(Path(__file__)),bank=key,historical_readers=previous,
                    readers={k:digest(HERE/k) for k in previous},old_36_compatible=True,physical=checks,
                    separate_qa_groups=20,qa_commands=commands,qa_real_training_updates=0))
    print("Both readers verified on native ladder tapes",checks,commands,flush=True)


if __name__=="__main__": main()
