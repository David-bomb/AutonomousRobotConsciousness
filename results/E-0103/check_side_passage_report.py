"""Проверка новых учебных вариантов на физических лентах и в обоих общих отчётах."""
import json
from review_revision import check_report
from pathlib import Path
import tempfile
from unittest.mock import patch
from check_detour_report import write
import family_report as reporter
from observed_side_passages import LEVELS, OUT
from protocol import HERE,course,digest,read
import verify_series as verifier


def main():
    key=digest(OUT/"train-bank.json")
    bank=read(OUT/"train-bank.json")["variants"]
    previous=read(OUT/"previous-readers/hashes.json")
    assert all(digest(OUT/"previous-readers"/k)==v for k,v in previous.items())
    for loader in (reporter.side_passage_tasks,verifier.side_passage_tasks):
        assert loader(key)=={"side-variants":bank}
        try:
            loader("0"*64)
        except AssertionError:
            pass
        else:
            raise AssertionError("Reader accepted an unrelated map hash")
    valid={r["task_id"]:r for r in bank}
    pairs=read(OUT/"width-pairs.json")["pairs"]["train"]
    native={t:read(OUT/"train"/(t+".json"))["levels"] for t in pairs}
    checks=0
    by={}
    for t,seq in pairs.items():
        for k,rid in zip(LEVELS,seq,strict=True):
            v=native[t][k]
            row=native[t]["native"]["row"] if rid==t else valid[rid]
            assert row["grid"]==v["row"]["grid"] and row["task_id"]==rid
            for record in (v["witness"],v["greedy"]):
                env=course.CourseRide(row)
                for i,c in enumerate(record["commands"],1):
                    assert env.step(int(c))[1]==(i==record["steps"])
                assert env.record()==dict(record,name=row["name"])
                checks+=1
            if rid!=t:
                v=v["greedy"]
                by.setdefault((row["family"],v["success"]),(row,dict(v,name=row["name"])))
    assert checks==840
    source=HERE/"runs/grpo-g4-orientation37-standard-s95002-elite-transfer/4096"
    base=read(source/"summary.json")
    lines=[]
    commands=0
    for row,r in by.values():
        commands+=r["steps"]
        lines.append(dict(group=len(lines)+1,task=row["task_id"],kind="width-qa",rides=[r],wins=int(r["success"]),
                          varying=False,accepted=True,commands=commands,updates=0))
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/"true-width-rides"
        folder=root/str(commands)
        cfg=dict(base["config"],side_passage_bank=key,course="width-qa",group=1,budget=commands)
        write(folder/"summary.json",dict(base,config=cfg,commands=commands,groups=len(lines),updates=0))
        (folder/"weights.pt").write_bytes((source/"weights.pt").read_bytes())
        for split in ("dev","stage"):
            for f in ("plan.json","rides.json"):
                write(folder/split/f,read(source/split/f))
        (root/"groups.jsonl").write_text("".join(json.dumps(r)+"\n" for r in lines),encoding="utf-8")
        res=reporter.audit(folder)
        assert res["distinct_tasks"]==len(lines) and res["train"]["wins"]==sum(g["wins"] for g in lines)
        walk=Path.glob
        def locate(path,pattern,*a,**kw):
            if path==HERE/"runs" and pattern=="*/*/summary.json":
                return iter([folder/"summary.json"])
            return walk(path,pattern,*a,**kw)
        def capture(path,value):
            assert path==HERE/"width-qa-verification.json"
            write(Path(temp)/"receipt.json",value)
        with patch.object(Path,"glob",locate),patch.object(verifier.course,"register",capture):
            verifier.verify("width-qa")
        proof=read(Path(temp)/"receipt.json")
        assert proof["unique_training_cost"]==dict(commands=commands,rides=len(lines),updates=0)
        assert proof["confirmed_by_tapes"]==base["dev"]
    assert reporter.audit(source)==read(source/"tape-audit.json")
    check_report(OUT/"report-check.json",dict(code=digest(Path(__file__)),bank=key,historical_readers=previous,
                    readers={k:digest(HERE/k) for k in previous},verified_tapes=checks,isolated_rides=len(lines),
                    isolated_commands=commands,training_updates=0,old_36_compatible=True))
    print("Width records and historical readers verified",checks,len(lines),commands,flush=True)


if __name__=="__main__":
    main()
