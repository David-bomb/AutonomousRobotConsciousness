"""Exercise the actual W6 opening scorer and record where its learned components load from."""
import json
import os
from pathlib import Path
import sys
from refit import OUT, DIP, STUDY, digest, read, save


def main():
    tree=OUT/"full/runtime"
    target=tree/"results/RL90-2steps"
    inputs=set()
    allowed=(tree,OUT/"trained")
    def observe(event,args):
        if event not in ("open","ctypes.dlopen") or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).absolute()
        if path.suffix.lower() not in (".pt",".dll",".bin"):return
        if path.is_relative_to(STUDY) or path.is_relative_to(DIP/"results"):
            if not any(path.is_relative_to(p) for p in allowed):raise ValueError(f"Loaded an unregistered original: {path}")
            inputs.add(path)
    sys.addaudithook(observe)
    os.environ.update(RL_REPRO_W6_STUDY=str(target),DIPLOM_ROOT=str(tree))
    import select_again
    import opening_model, fuel_policy, runtime
    for mod in (select_again.search,opening_model,fuel_policy,runtime):
        if not Path(mod.__file__).resolve().is_relative_to(tree):raise ValueError(mod.__file__)
    bank=DIP/"results/E-0016/data/train.jsonl"
    maps=list(map(json.loads,bank.read_bytes().splitlines()))
    from torch import inference_mode
    with inference_mode():
        for row in maps[:3]:
            env=runtime.env_for(row);pair=(None,None)
            while env.status==runtime.Status.RUNNING:
                view=env.view
                q,_=opening_model.scores(view,pair,opening_model.options()[1])
                pair=view.fuel_distance,view.repair_distance
                env.step(runtime.MOVES[int(q.argmax())])
    required=(OUT/"trained/opening.pt",target/"survey/path-head.pt",target/"survey/spatial.pt")
    report=dict(maps=[m["name"] for m in maps[:3]],before_additional_load=sorted(str(p) for p in inputs))
    # Activation of the service correction is state-dependent. Also verify its
    # lazy loader directly in case none of these three starts reaches that state.
    fuel_policy.image()
    if set(required)-inputs:raise ValueError(f"Unobserved learned inputs: {set(required)-inputs}")
    report["module_sources"]={m.__name__:str(m.__file__) for m in (opening_model,fuel_policy,runtime)}
    report["sha256"]={str(p):digest(p) for p in sorted(inputs)}
    save(OUT/"full/runtime-check.json",report)
    print(len(inputs),"file loads verified",flush=True)


if __name__=="__main__":main()
