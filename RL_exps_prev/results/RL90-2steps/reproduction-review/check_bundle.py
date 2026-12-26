"""Restore each model into a fresh tree and reproduce its complete first dev trajectory."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from model_bundle import materialize, digest

HERE=Path(__file__).resolve().parent
DIP=Path("C:/Users/David/University/Diplom")
ARCHIVE=HERE/"refitted-models.zip"


def one(spec,output):
    sys.path.insert(0,str(DIP/"results/RL90-2steps/verify"))
    import evaluate
    evaluate.setup(spec)
    row=json.loads((DIP/"results/E-0016/data/dev.jsonl").read_bytes().splitlines()[0])
    (output/"dev").mkdir(parents=True)
    evaluate.drive((row,"dev",output,digest(spec)))


def check():
    reports={}
    with ZipFile(ARCHIVE) as arc:
        models=json.loads(arc.read("models.json"))
    starts={**json.loads((HERE/"final-inputs.json").read_bytes()),**json.loads((HERE/"additional-inputs.json").read_bytes())}
    for name,model in models.items():
        with TemporaryDirectory(prefix="diplom-refit-") as location:
            work=Path(location)
            restored=work/"model"
            materialize(ARCHIVE,DIP,name,restored)
            spec=restored/model["seal"]
            subprocess.run([sys.executable,"-B","-X","utf8",__file__,str(spec),str(work/"control")],
                           env=dict(os.environ,DIPLOM_ROOT=str(restored)),check=True)
            fresh,=(work/"control/dev").glob("*.jsonl.gz")
            reference=HERE/starts[name]["control"]/"dev"/fresh.name
            if digest(fresh)!=digest(reference):raise ValueError(f"Restored {name} behaves differently on {fresh.name}")
            reports[name]=dict(seal=digest(spec),tape=fresh.name,identical_gzip_sha256=digest(fresh))
    (HERE/"bundle-check.json").write_text(json.dumps(reports,indent=2)+"\n",encoding="utf8")
    print(len(reports),"fully restored models reproduced their native score tapes")


if __name__=="__main__":
    if len(sys.argv)==3:one(Path(sys.argv[1]),Path(sys.argv[2]))
    else:check()
