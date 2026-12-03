"""Verify the frozen no-sensor feature tensors on the actual tune views without making new trips."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
sys.path.insert(0,str(BR))
from actor86 import Actor,BlindView,Head,MOVES

def main():
    report=json.loads((BR/"runs/CW02b/result.json").read_bytes())
    listed={r["name"]:r for r in report["maps"]}
    cases={}
    for line in (BR/"runs/CW01/queries.jsonl").read_bytes().splitlines():
        r=json.loads(line)
        if not r["prefix"]:
            cases[r["name"]]=r["observation"]
    assert set(cases)==set(listed) and len(cases)==20
    budget=json.loads((BR/"runs/CW01/result.json").read_bytes())["budget"]
    torch.manual_seed(86003);torch.set_num_threads(1);net=Head().eval()
    tape=hashlib.sha256();orig=[]
    def snapshot(v):
        a=Actor("none",budget)
        x,p=a.inputs(v)
        with torch.no_grad():s=net(torch.from_numpy(x),torch.from_numpy(p)).numpy()
        a.clear()
        return x,p,s
    for name,q in sorted(cases.items()):
        v=BlindView(tuple(q["memory"]),tuple(q["window"]),tuple(q["position"]),q["dx"],q["dy"],
                    q["fuel_distance"],q["repair_distance"],None,None)
        fixed=snapshot(v)
        assert listed[name]["starting_action"]==int(fixed[-1].argmax())
        for z in fixed:tape.update(z.tobytes())
        for fd,rd in ((None,None),(0,0),(7,19),(None,4),(2,None)):
            alt=snapshot(replace(v,fuel_distance=fd,repair_distance=rd))
            assert all(np.array_equal(a,b) for a,b in zip(fixed,alt))
    result=dict(maps=20,paired_perturbations=100,common_tensor_sha256=tape.hexdigest(),same_inputs_priors_logits=True)
    with (HERE/"CW02b-audit.json").open("x",encoding="utf-8") as file:json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
