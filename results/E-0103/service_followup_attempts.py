"""Аудит запусков с повторным допуском до первого измерения. Исходные записи остаются неизменными."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
from protocol import HERE,digest,read
import service_followup_audit as audit
from review_revision import original_digest
from service_followup_recheck import append
from service_skills_maps import freeze

EVENTS=audit.events
LOG=HERE/"events.jsonl"
TRANSITIONS=HERE/"queue-upgrade/transitions.jsonl"

def split_attempts(transitions,logs):
    roster=read(HERE/"phase-roster.json")
    valid_rosters={sha256((json.dumps(roster[:m],ensure_ascii=False,indent=2)+"\n").encode()).hexdigest():m for m in range(80,len(roster)+1)}
    separate=set()
    for i,entry in enumerate(roster[79:],80):
        title,marker,script=entry
        branch=HERE/Path(marker).parent
        attempts=[j for j,t in enumerate(transitions) if t["marker"]==marker]
        if not attempts or transitions[attempts[-1]]["event"]!="end":continue
        current=read(branch/"admission.json")
        assert current["index"]==i and current["entry"]==entry
        first=transitions[attempts[0]]
        if current["time"]<=first["time"]:continue
        # A previous admission must exist and be linked by its exact receipt and code.
        assert current.get("version",0)>1 and current.get("replaced")
        v=current["version"]
        parents={}
        for k in range(v,0,-1):
            d=branch/"versions"/f"v{k}"
            reg=read(d/"admission.json")
            assert reg["entry"]==entry and reg["index"]==i and reg.get("version",1)==k
            assert reg["registration"]==digest(d/"registration.json")==read(d/"check.json")["registration"]
            assert reg["check"]==digest(d/"check.json")
            code=read(d/"registration.json")["driver"]
            assert code==digest(d/script)
            receipt=digest(d/"admission.json")
            if k==v:
                assert receipt==digest(branch/"admission.json") and code==original_digest(HERE/script)
            else:
                assert receipt==parents[k+1]["replaced"] and reg["time"]<parents[k+1]["time"]
            parents[k]=dict(time=reg["time"],code=code,admission=receipt,replaced=reg.get("replaced"))
        starts=[]
        for j in attempts:
            row=transitions[j]
            assert row["script"]==script and row["title"]==title and valid_rosters[row["roster"]]>=i
            matches=[k for k,p in parents.items() if p["time"]<=row["time"]]
            assert matches
            version=max(matches)
            assert parents[version]["code"]==row["code"]
            starts.append(dict(revision=version,transition=row))
            if version!=v:
                assert row["event"]=="begin"
                separate.add(j)
        good=next(x["transition"]for x in starts if x["revision"]==v)
        assert good["event"]=="begin" and starts[-1]["revision"]==v
        assert first["time"]<current["time"]<=good["time"]
        early=[rec for rec in logs if first["time"]<=rec["time"]<good["time"]]
        assert not early, "Events under superseded code require a separate measurement audit"
        assert all(m["time"]>=good["time"]for m in logs if m.get("folder","").startswith(branch.name+"/"))
        freeze(audit.OUT/f"attempts-{i}.json",dict(driver=original_digest(Path(__file__)),phase=i,admissions=parents,attempts=starts,
            original_start=first["time"],successful_start=good["time"],events_before_new_start=len(early),
            meaning="Every admission and begin preserved. Only attempts with no events and a verified superseded admission are accounted separately. Main receipt starts from the first approved launch with the final code."))
    return [t for j,t in enumerate(transitions)if j not in separate]

def main(check=False):
    transitions=list(EVENTS(TRANSITIONS))
    logs=list(EVENTS(LOG))
    accepted=split_attempts(transitions,logs)
    assert len(accepted)<len(transitions)
    print("Separately recorded launches with no events",len(transitions)-len(accepted),flush=True)
    if check:return
    def snapshot(file):
        if file==TRANSITIONS:return iter(accepted)
        assert file==LOG
        return iter(logs)
    with patch.object(audit,"freeze",append),patch.object(audit,"events",snapshot):
        audit.main()

if __name__=="__main__":
    assert sys.argv[1:] in ([],["--check-attempts"])
    main(len(sys.argv)>1)
