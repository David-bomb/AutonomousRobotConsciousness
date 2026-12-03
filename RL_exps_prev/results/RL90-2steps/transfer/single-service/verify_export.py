"""Run the exported policy through its normal eight-score call from real training starts."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from service_runtime import ROOT
from shared import MOVES,Status,make_env,pair,rows

def main():
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"results/RL90-2steps/transfer/single-service"
    spec=importlib.util.spec_from_file_location("independent_single_service_entry",folder/"single_service_policy.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.load();bank,_=rows("seq2");lookup={r["geometry"]:r for r in bank}
    docs=[json.loads(l) for l in (folder/"sealed-seq2.jsonl").read_bytes().splitlines()]
    docs.sort(key=lambda r:(not bool(r["results"]["sealed"]["changes"]),r["geometry"]))
    selected=docs[:2]+docs[-1:]
    out=[]
    for doc in selected:
        env=make_env(lookup[doc["geometry"]]);h=(None,None);actions=[]
        while env.status is Status.RUNNING:
            v=env.view;s=model.scores(v,h)
            assert s.shape==(8,)
            a=int(s.argmax());actions.append(str(a));env.step(MOVES[a]);h=pair(v)
        t=doc["results"]["sealed"]
        assert env.status.name==t["status"] and "".join(actions)==t["actions"]
        out.append(dict(geometry=doc["geometry"],actions=len(actions),status=env.status.name))
    production=[m.__file__ for n,m in sys.modules.items() if n.startswith("_diplom_wave4_single_service_") and getattr(m,"__file__",None)]
    assert production and all(Path(p).resolve().parent==folder.resolve() for p in production)
    print(json.dumps(dict(seal=sha256((folder/"freeze.json").read_bytes()).hexdigest(),checks=out,modules=production),indent=2))
if __name__=="__main__":main()
