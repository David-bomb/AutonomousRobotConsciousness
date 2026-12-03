"""Copy this experiment's immutable files to its prescribed Diplom folder."""
import shutil
import sys
import json
from station_banks import HERE,RUN,sha

def main():
    dest=RUN/"witness/specific-stations";dest.mkdir(parents=True,exist_ok=True)
    names={"station_policy.py","frozen.pt","seal.json","freeze.json","pick-design.json","bank-registration.json","training-report.json"}
    if sys.argv[1]=="complete":
        index=json.loads((HERE/"artifact-index.json").read_bytes())
        names.update([a["file"] for a in index["archives"]]);names.update(index["files"])
        names.update(["artifact-index.json","package-check.json","publish_witness.py","verify_witness.py","pick-design-original.json","submission.json"])
        names.update([p.name for pat in ("*-maps.jsonl","*-generator-truth.json") for p in HERE.glob(pat)])
    else:assert sys.argv[1]=="freeze"
    for name in sorted(names):
        assert "/" not in name and "\\" not in name
        p=HERE/name;out=dest/name;digest=sha(p)
        if not out.exists():shutil.copyfile(p,out)
        assert sha(out)==digest,name
    print(len(names),str(dest),sha(dest/"seal.json"))

if __name__=="__main__":main()
