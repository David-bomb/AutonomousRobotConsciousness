"""Re-evaluate W1 after the independent refit, including the historical fixed shortlist."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from refit import OUT, SURVEY, DIP, digest, save


RL = DIP/"results/RL90-2steps"


def read(path):
    return json.loads(path.read_bytes())


def selection():
    sys.path.insert(0,str(SURVEY))
    os.environ["RL90_PATH_HEAD"] = str(OUT/"path-pilot.pt")
    os.environ["RL90_DEPARTURE"] = "v2"
    import search
    import path_model
    import torch
    path_model.HERE = OUT  # The newly rebuilt 600-map dictionary.
    search.HERE = OUT
    torch.set_num_threads(1)
    reference=RL/"wave1/selection.json"
    plan=read(reference)["training_episodes"]
    bank=DIP/"results/E-0016/data/train.jsonl"
    maps=list(map(json.loads,bank.read_bytes().splitlines()))
    evidence={};differences=[]
    for stage,n,ids,offset in (("fit",plan["screen_maps"],list(range(plan["variants"])),0),
                               ("pick",plan["selection_maps"],plan["selection_variants"],100)):
        block=[maps[offset+25*t+j] for j in range(25) for t in range(4)][:n]
        folder=OUT/"action-search"/"path-pilot"/stage
        folder.mkdir(exist_ok=True,parents=True)
        totals=dict.fromkeys(ids,0)
        for idx,row in enumerate(block,1):
            search.drive((row,ids,stage,"paths","path-pilot"))
            for i in ids:
                filename=f"{row['name']}.{i}.json"
                r=read(folder/filename)
                if r!=read(SURVEY/"action-search"/"path-pilot"/stage/filename):
                    differences.append(filename)
                totals[i]+=r["outcome"]=="SUCCESS"
            if idx%25==0: print(stage,idx,flush=True)
        evidence[stage]=totals
    winner=max(ids,key=lambda i:totals[i])
    same=(winner==read(reference)["selected"] and search.candidates()[winner]==tuple(read(reference)["parameters"])
          and not differences)
    save(OUT/"wave1-selection-check.json",dict(same=same,winner=winner,stages=evidence,differences=differences))
    if not same: raise ValueError("Selection differs; retain rollback")


def control(full=False):
    sys.path.insert(0,str(OUT.parent))
    from frozen_validation import run
    if not read(OUT/"wave1-selection-check.json")["same"]:raise ValueError("Selection differs")
    replacements={f"results/RL90-2steps/wave1/{n}":OUT/n for n in ("path-pilot.pt","paths.bin")}
    if full:
        import shutil
        parents=OUT.parent/"w4/parents"
        additional={"results/verification-rl80/wave3-conservative/model.pt":parents/"conservative-root/results/E-0016/prev-two/conservative/frozen.pt",
                    "results/RL90-2steps/wave1/train-reserve-weights.json":parents/"departure/train-reserve-weights.json"}
        for name,path in additional.items():
            dest=OUT/"runtime"/name
            if digest(path)!=digest(dest):raise ValueError(f"Changed W1 ancestor: {path}")
            temporary=dest.with_name(dest.name+".refitted")
            shutil.copyfile(path,temporary)
            os.replace(temporary,dest)
        replacements.update(additional)
    check=run("wave1",OUT,replacements,output_name="wave1-full-control" if full else None)
    if check["differing_step_logs"] or check["differing_outcomes_or_actions"]:
        raise ValueError("Control differs; retain rollback")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=("selection","control","full-control"))
    args=p.parse_args()
    if not (OUT/"rollback.zip").is_file():raise RuntimeError("Missing backup")
    if not all(r["new"]==r["old"] for r in read(OUT/"fit-check.json").values()):
        raise RuntimeError("Unexpected refit; retain reference and evaluate it separately")
    if args.stage=="selection":selection()
    else:control(full=args.stage=="full-control")
