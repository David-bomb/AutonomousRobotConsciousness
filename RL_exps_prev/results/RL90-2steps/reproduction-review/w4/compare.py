"""Compare newly computed ledgers and all eight step scores against the backup, outside the training process."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import math
import struct
HERE=Path(__file__).resolve().parent
CLEAN=HERE/"clean/results/RL90-2steps"
FUEL=CLEAN/"fuelreturn"
OUT=HERE/"computed"
PREFIX="results/RL90-2steps/"
def check(test,text):
    if not test:raise ValueError(text)
def digest(data):return sha256(data).hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    receipt={}
    with ZipFile(HERE/"backup/original-w4.zip") as z:
        def original(n):return z.read(PREFIX+n)
        def compare_file(p,name):
            b=p.read_bytes();check(b==original(name),name);return digest(b)
        receipt["gate"]={n:compare_file(FUEL/n,"fuelreturn/"+n) for n in ("gate.pt","gate-data.npz","gate-train.json")}
        receipt["selection"]={n:compare_file(FUEL/n,"fuelreturn/"+n) for n in ("weights.json","pick-configs.json","reported-configs.json")}
        receipt["fit_and_pick"]={}
        for label in ("direct-fit","proof-fit","surveys-fit","combination-fit","learned-fit","ensemble-fit","control-fit",
                      "selection-fit","selection-pick","control-pick","reported-A","reported-B","reported-dev"):
            f=FUEL/(label+".jsonl"); b=f.read_bytes()
            h=compare_file(f,"fuelreturn/"+f.name)
            s=compare_file(FUEL/(label+"-summary.json"),"fuelreturn/"+label+"-summary.json")
            runs=[t for line in b.splitlines() for t in json.loads(line)["results"]]
            receipt["fit_and_pick"][label]=dict(full_ledger_sha256=h,summary_sha256=s,episodes=len(runs),steps=sum(t["steps"] for t in runs))
        receipt["control"]={}
        archive_episodes=json.loads(original("wave4-control/episodes.json"))
        old_seal=json.loads(original("wave4/seal.json"));new_seal=read(CLEAN/"wave4/seal.json")
        differences={n:[h,new_seal["files"].get(n)] for n,h in old_seal["files"].items() if h!=new_seal["files"].get(n)}
        check(set(differences)=={"../fuelreturn/freeze.json"},differences)
        check(new_seal["files"].keys()==old_seal["files"].keys() and new_seal["extra_train"]==old_seal["extra_train"],"seal coverage")
        receipt["metadata"]={"seal_difference":differences,"gate_report":receipt["gate"]["gate-train.json"]}
        receipt["qualification"]={}
        for tag in ("A","B","dev","C","D"):
            if tag in ("C","D"):
                old=list(map(json.loads,original("wave4-training/"+tag+".jsonl").splitlines()))
                expected={r["geometry"]:(r["actions"],r) for r in old}
            else:
                old=list(map(json.loads,original("fuelreturn/reported-"+tag+".jsonl").splitlines()))
                expected={r["geometry"]:(bytes(map(int,r["results"][3]["actions"])).hex(),r["results"][3]) for r in old}
            cases=list((OUT/"evaluation").glob(tag+".*.json"));check(len(cases)==100,tag)
            stats=Counter()
            for p in cases:
                run=read(p);actions,ref=expected[run["geometry"]]
                check(actions==run["actions"] and all(ref[n]==run["final"][n] for n in ("outcome","steps","refuels","repairs")),p)
                stats.update(episodes=1,success=int(run["final"]["outcome"]=="SUCCESS"),action_count=run["final"]["steps"])
            receipt["qualification"][tag]=dict(stats)
        for ref in archive_episodes:
            split=ref["split"];name=ref["id"]
            rec=read(OUT/"evaluation"/(split+"."+name+".json"))
            check(rec["final"]==ref["final"] and digest(bytes.fromhex(rec["actions"]))==ref["actions_sha256"],name)
            check(all(rec[n]==ref[n] for n in ("geometry","tier","initial")),name)
            s=sha256();nsteps=0
            with gzip.open(BytesIO(original("wave4-control/"+split+"/"+name+".jsonl.gz")),"rb") as stream:
                for line in stream:
                    step=json.loads(line)
                    if not isinstance(step,list):continue
                    values=[-math.inf if x is None else x for x in step[9]];s.update(struct.pack("<8d",*values));nsteps+=1
            check(s.hexdigest()==rec["scores_sha256"] and nsteps==ref["final"]["steps"],(name,"all eight float64 scores"))
            stats=receipt["control"].setdefault(split,Counter())
            stats.update(episodes=1,success=int(rec["final"]["outcome"]=="SUCCESS"),steps=nsteps,float64_scores=nsteps*8)
        check(all(v["episodes"]==100 for v in receipt["control"].values()),"control size")
        receipt["progression"]=dict(archived=json.loads(original("wave4-decision.json")),computed=read(CLEAN/"wave4-decision.json"))
        for key in ("totals","promoted"):check(receipt["progression"]["archived"][key]==receipt["progression"]["computed"][key],key)
    (HERE/"w4-comparison.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt["control"]))
if __name__=="__main__":main()

