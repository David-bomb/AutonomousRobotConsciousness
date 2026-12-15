"""List local code/weights imported or opened by the four W6 selection competitors."""
import os
from pathlib import Path
import sys
from refit import DIP, OUT, STUDY, SURVEY, save


def main():
    from json import loads
    paths=set()
    def audit(event,args):
        if event not in ("open","ctypes.dlopen") or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).absolute()
        if p.suffix.lower() in (".py",".dll",".npz",".bin",".pt",".json") and p.is_relative_to(STUDY):
            paths.add(p.relative_to(STUDY).as_posix())
    sys.addaudithook(audit)
    sys.path[:0]=[str(STUDY),str(SURVEY),str(STUDY/"fuelreturn")]
    import fresh_compare
    import choose_wave6, compare_wave6
    import search, grouped_search
    import torch
    from importlib import import_module
    torch.set_num_threads(1)
    from runtime import env_for
    rows=list(map(loads,(DIP/"results/E-0016/data/train.jsonl").read_bytes().splitlines()))
    for candidate,source in (("opening","opening_model"),("paired","counterfactual_actor"),("grammar","grammar_policy"),("switch","physical_switch")):
        m=import_module(source);params=m.options()
        for row in (rows[0],rows[76]):
            with torch.inference_mode():
                grouped_search.drive(env_for(row),row,list(range(len(params))),candidate,params,m.scores,None)
    for module in list(sys.modules.values()):
        name=getattr(module,"__file__",None)
        if isinstance(name,str):
            p=Path(name).absolute()
            if p.is_relative_to(STUDY) and p.suffix==".py":paths.add(p.relative_to(STUDY).as_posix())
    selected=sorted(n for n in paths if not n.startswith("reproduction-review/"))
    save(OUT/"selection-runtime-inputs.json",selected)
    print(len(selected),"observed inputs",flush=True)


if __name__=="__main__":main()
