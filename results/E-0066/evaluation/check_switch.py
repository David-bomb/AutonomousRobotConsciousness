"""Reconcile per-step frame records and paired scores of S02v without driving maps."""
from hashlib import sha256
import json
from pathlib import Path
from check_frames import HERE,BR,RESULTS,REFERENCES,table,compare

def main():
    folder=BR/"runs/S02v"
    summary=json.loads((folder/"summary.json").read_bytes())
    inputs=json.loads((folder/"inputs.json").read_bytes())
    code=sha256((BR/"switch66.py").read_bytes()).hexdigest()
    assert code==inputs["code"]["results/E-0066/switch66.py"]=="7bb1bba5850cc26d64c33e2316b587bc57b6c192559d10c63fe273bb0edb0ae2"
    assert (HERE/"S02v-admission.md").stat().st_mtime<=(folder/"inputs.json").stat().st_mtime
    report={}
    for arm,(ref,h) in REFERENCES.items():
        path=RESULTS/ref
        assert sha256(path.read_bytes()).hexdigest()==h
        logs=folder/(arm+".jsonl")
        tab=table(logs)
        comparison=compare(tab,table(path))
        changed=0
        for r in tab.values():
            seq=r["frames"]
            assert len(seq)==r["steps"]==len(r["moves"]) and set(seq)<=set("01234567")
            switches=sum(a!=b for a,b in zip(seq,seq[1:]))
            assert switches==r["switches"]
            changed+=switches
        assert summary[arm]["score"]==comparison["score"] and summary[arm]["switches"]==changed
        assert all(len(summary[arm][k])==comparison[k] for k in ("gains","losses","changed"))
        report[arm]=dict(**comparison,episodes=len(tab),steps=sum(r["steps"] for r in tab.values()),frame_switches=changed,
                         episodes_sha256=sha256(logs.read_bytes()).hexdigest())
    with (HERE/"S02v-audit.json").open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2)
        file.write("\n")
    print(json.dumps(report))

if __name__=="__main__":
    main()
