"""Сверка дополнений после 79-й фазы. Считаем только новые физические команды GRPO."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from protocol import DEV, HERE, course, digest, read
from verify_series import evaluate
from resume_audit_20261213 import costs,events
from service_skills_maps import freeze
from review_revision import original_digest

OUT=HERE/"service-followup/audit"


def main():
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    roster=read(HERE/"phase-roster.json")
    transitions=list(events(HERE/"queue-upgrade/transitions.jsonl"))
    logs=list(events(HERE/"events.jsonl"))
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    assert len(ids["dev"])==len(ids["stage"])==100
    cumulative=Counter()
    receipts={}
    used=set()
    # The target ended phase 221 mid-course. service_close221.py audits that receipt.
    verifier=original_digest(Path(__file__))
    for i,entry in enumerate(roster[79:220],80):
        title,marker,script=entry
        root=(HERE/marker).parent
        events_=[d for d in transitions if d["marker"]==marker]
        if not events_ or events_[-1]["event"]!="end":break
        assert all(d["event"]=="begin" for d in events_[:-1])
        start,end=events_[0]["time"],events_[-1]["time"]
        reg=read(root/"admission.json")
        assert reg["time"]<=start and reg["entry"]==entry and reg["index"]==i
        assert read(root/"roster-before.json")==roster[:i-1] and digest(root/"roster-before.json")==reg["previous"]
        assert hashlib.sha256((json.dumps(roster[:i],ensure_ascii=False,indent=2)+"\n").encode()).hexdigest()==reg["roster"]
        assert digest(root/"check.json")==reg["check"] and digest(root/"registration.json")==reg["registration"]
        assert read(root/"registration.json")["driver"]==events_[-1]["code"]==original_digest(HERE/script)
        assert events_[-1]["receipt"]==digest(HERE/marker)
        point={}
        latest={}
        fits={}
        counts=Counter()
        for e in logs:
            if not start<=e["time"]<=end or e["event"] not in ("measured","elite-donor-measured"):continue
            key=e["folder"]
            path=HERE/key
            assert key not in point and ".." not in path.parts
            s=read(path/"summary.json")
            assert evaluate(path,s,ids,stages)==e["weights"]==s["weights"]
            assert s["dev"]==e["dev"] and s["stage"]==e["stage"]
            online=e["event"]=="measured"
            point[key]=dict(weights=s["weights"],dev=s["dev"],stage=s["stage"],online=online,
                            tapes={k:digest(path/k/"rides.json") for k in ids})
            if online:
                assert path.parent.parent==HERE/"runs"
                a=read(path/"tape-audit.json")["train"]
                assert all(a[k]==s[k] for k in ("commands","groups"))
                assert a["rides"]==a["groups"]*s["config"]["group"]
                profile=read(path/"reward-profile.json")["quarters_by_commands"]
                assert sum(q["rides"] for q in profile if q)==a["rides"]
                point[key]["mean_return"]=sum(q["total_return"] for q in profile if q)/a["rides"]
                if s["dev"]>=41 and (path/"dev-native-cpu-replay.json").exists():
                    v=read(path/"dev-native-cpu-replay.json")
                    assert v["all_records_equal"] and v["n"]==100 and v["weights"]==s["weights"] and v["bank"]==digest(DEV)
                    assert v["tape"]==point[key]["tapes"]["dev"] and v["dev"]==s["dev"]
                    point[key]["commands_verified"]=v["commands"]
                latest[path.parent]=s
                counts["online"]+=1
            else:
                assert s["step"]==e["updates"] and s["step"]>fits.get(path.parent,0)
                fits[path.parent]=s["step"]
                counts["preparatory"]+=1
        counts["prep_updates"]=sum(fits.values())
        counts["prep_runs"]=len(fits)
        counts["branches"]=len(latest)
        branches={}
        for folder,s in latest.items():
            assert folder not in used
            used.add(folder)
            expense=costs(folder,s,{})
            branches[folder.relative_to(HERE).as_posix()]=expense
            counts.update(expense)
        best=max((p["dev"] for p in point.values() if p["online"]),default=None)
        result=dict(code=verifier,checks=original_digest(HERE/"resume_audit_20261213.py"),phase=i,start=start,end=end,
                admission=digest(root/"admission.json"),marker=digest(HERE/marker),best_online_dev=best,points=point,
                counts=counts,expenses=branches)
        receipt=OUT/f"phase-{i}.json"
        freeze(receipt,result)
        receipts[str(i)]=digest(receipt)
        cumulative.update(counts)
        print(i,counts["online"],counts["preparatory"],counts["commands"],best,flush=True)
    if receipts:
        freeze(OUT/f"through-{i if str(i) in receipts else i-1}.json",dict(phases=receipts,counts=cumulative,
            note="Only training commands after phase 79. Excludes evaluations, offline analyses, other releases and teacher preparation. No reuse cost."))
        print(dict(cumulative),flush=True)


if __name__=="__main__":main()
