"""Audit one synthetic public inference without loading a level, a bank, or the teacher."""
from collections import Counter
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch


HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
RESULTS=BRANCH.parent
ROOT=RESULTS.parent


def main():
    pin=json.loads((HERE/"Q05-pins.json").read_bytes())
    allowed={RESULTS/p:h for p,h in pin["sha256"].items() if Path(p).suffix in {".pt",".py",".dll"}}
    old=json.loads((RESULTS/"E-0035/handoff-manifest.json").read_bytes())["code_and_data"]
    sources={}
    for path in ("E-0021/learned-frontier/learned.cpp","E-0021/frontier/frontier.cpp","E-0020/spatial/spatial.cpp"):
        h=sha256((RESULTS/path).read_bytes()).hexdigest()
        assert h==old["results/"+path]
        sources[path]=h
    reads=Counter()
    binaries=Counter()

    def monitor(event,args):
        if event not in {"open","ctypes.dlopen"} or not args or not isinstance(args[0],str):
            return
        path=Path(args[0]).resolve()
        if not path.is_relative_to(RESULTS):
            return
        if event=="ctypes.dlopen":
            assert path in allowed
            binaries[path]+=1
        elif path.suffix in {".pt",".jsonl",".json",".npz",".dll"}:
            assert path in allowed
            reads[path]+=1

    torch.set_num_threads(1)
    sys.path[:0]=[str(RESULTS/"E-0018"),str(ROOT),str(BRANCH)]
    sys.addaudithook(monitor)
    from policy import BlindView
    from policy_impl import load_policy
    weights=BRANCH/pin["weights"]
    actor=load_policy(weights)
    memory=("#######","#F....#","#.....#","#..?.R#","#######")
    observation=BlindView(memory,("F..","...","..?"),(2,2),3,0,1,3,None,None)
    action=actor(observation)
    assert set(reads)=={p for p in allowed if p.suffix==".pt"}
    assert set(binaries)=={p for p in allowed if p.suffix==".dll"}
    captured={str(p.relative_to(RESULTS)):{"count":n,"hash":allowed[p]} for p,n in reads.items()}
    dlls={str(p.relative_to(RESULTS)):{"count":n,"hash":allowed[p]} for p,n in binaries.items()}
    assert all(sha256(p.read_bytes()).hexdigest()==v for p,v in allowed.items())
    result=dict(scope="single synthetic BlindView, separate process",probe_action=action.name,
                observation_fields=[v.name for v in fields(observation)],data_reads=captured,native_loads=dlls,include_sources=sources)
    # The audit hook is still active. The report is written under its explicit local output path.
    dest=HERE/"Q05/synthetic-input-audit.json"
    allowed[dest]=None
    with dest.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result)


if __name__=="__main__":
    main()
