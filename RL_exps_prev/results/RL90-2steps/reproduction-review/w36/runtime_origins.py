"""Verify where the policy actually opens W36, W9, W4 and spatial weights."""
import json
import os
from pathlib import Path
import sys
from prepare import sha, write
from w36_runtime import BRANCH_OUT, ROOT, RELEASE, RL


def main():
    import torch
    torch.set_num_threads(1)
    sys.path[:0]=[str(RL/"witness/specific-stations"),str(ROOT)]
    observed=set()
    def audit(event,args):
        if event=="open" and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0]))
            if path.suffix in {".pt",".json"} and "results" in path.parts:
                observed.add(path.resolve())
    sys.addaudithook(audit)
    import station_policy
    assert station_policy.DIP.resolve()==ROOT.resolve()
    controller=station_policy.load((RELEASE/"nearest-frozen.pt").read_bytes())
    assert controller.previous==(None,None)
    solver=station_policy.parent()
    stationary=station_policy.margin.previous
    stationary.image()
    stationary.backend()
    names={"candidate":RELEASE/"nearest-frozen.pt","wave9_choice":RL/"wave9/selection.json",
           "first":RL/"transfer/first-choice/frozen.pt","spatial":RL/"survey/spatial.pt",
           "wave4_choice":RL/"fuelreturn/weights.json"}
    for key,path in names.items():
        assert path.resolve() in observed,(key,path,observed)
    assert all(ROOT in p.parents for p in observed),observed
    record={key:dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for key,p in names.items()}
    write(BRANCH_OUT/"runtime-origins.json",dict(read=record,root=str(ROOT),
          torch=str(torch.__version__),parent_family=("combined" if solver.top is not None else "first"),
          config=controller.cfg,registered=sha(RELEASE/"seal.json")))


if __name__=="__main__":
    main()
