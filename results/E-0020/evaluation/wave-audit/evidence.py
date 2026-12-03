"""Проверка отбора по покартным исходам, CUDA-журналов и копий весов без поездок."""
import json
import hashlib
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stages import stage, rows, HERE, EXP


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state(path):
    return torch.load(path,weights_only=True,map_location="cpu")


def identical(a,b,group=""):
    x,y=state(a),state(b)
    keys={k for k in x if k.startswith(group)}
    assert keys and keys=={k for k in y if k.startswith(group)}
    return all(torch.equal(x[k],y[k]) for k in keys)


def audit():
    c,n,b,j,p=[EXP/branch/"runs" for branch in ("completion","inpaint","belief","vision","posterior")]
    comparisons={
        "C02":(c,"C02-{:02}-dev.jsonl",(8,16,24),False),
        "N03":(n/"N03","rl-{:02}.jsonl",(4,8,12),True),
        "B02":(b/"B02","rl-{:02}.jsonl",(4,8,16),True),
        "J01s":(j/"J01s","epoch-{:02}.jsonl",(4,8,12),True),
        "J02":(j/"J02","update-{:02}.jsonl",(4,8,16),True),
        "P02":(p/"E20-P02","u{}.jsonl",(8,16,24),False)}
    selected={}
    for label,(folder,pattern,steps,tiebreak_steps) in comparisons.items():
        scores={}
        for u in steps:
            data=stage(folder/pattern.format(u))
            successes=[r["steps"] for r in data.values() if r["success"]]
            scores[u]=[len(successes),sum(successes)]
        best=max(scores,key=lambda u:(scores[u][0],-scores[u][1] if tiebreak_steps else 0,-u))
        selected[label]={"step":best,"scores_and_successful_steps":scores}
    checks={
        "C_frozen_selection":identical(c/"frozen.pt",c/f'rl-{selected["C02"]["step"]:02}.pt'),
        "N_road_net_frozen":identical(n/"N03/frozen.pt",n/"N01/geometry.pt","roads."),
        "N_frozen_selection":identical(n/"N03/frozen.pt",n/"N03"/f'rl-{selected["N03"]["step"]:02}.pt'),
        "B_frozen_selection":identical(b/"B02/frozen.pt",b/"B02"/f'rl-{selected["B02"]["step"]:02}.pt'),
        "J02_initial_is_selected_J01s":identical(j/"J02/initial.pt",j/"J01s/frozen.pt"),
        "J02_frozen_selection":identical(j/"J02/frozen.pt",j/"J02"/f'update-{selected["J02"]["step"]:02}.pt'),
        "P02_replay_selection_sha":sha(p/"E20-P01"/f'u{selected["P02"]["step"]}.pt')}
    assert all(checks.values())
    logs={"C02":(c/"C02-updates.jsonl","physical_head_delta_l2","probe_max_probability_delta"),
          "N03":(n/"N03/updates.jsonl","parameters","logit_delta"),
          "B01":(b/"B01/updates.jsonl","weights","logits"),"B02":(b/"B02/updates.jsonl","weights","logits"),
          "J02":(j/"J02/updates.jsonl","parameter_max_delta","max_logit_delta"),
          "P01":(p/"E20-P01/updates.jsonl","parameter_delta_l2","logit_delta_max")}
    rl={}
    for label,(path,wt,output) in logs.items():
        data=rows(path)
        weight_min=min(max(r[wt].values()) if isinstance(r[wt],dict) else r[wt] for r in data)
        logit_min=min(r[output] for r in data)
        assert weight_min>0 and logit_min>0
        devices=sorted({r["device"] for r in data if "device" in r}) or [json.loads((j/"J02/manifest.json").read_bytes())["device"]]
        rl[label]={"updates":len(data),"devices":devices,"weight_measure":wt,"minimum":weight_min,
                   "output_measure":output,"min_output_change":logit_min,"sha256":sha(path)}
    restored={}
    for label,start,imitation,end in [("C",c/"C00-dev.jsonl",c/"C01-dev.jsonl",HERE/"C04/outcomes.jsonl"),
                                     ("J",j/"J00/dev.jsonl",j/"J01s/epoch-08.jsonl",HERE/"J03/outcomes.jsonl")]:
        wins=[{k for k,r in stage(f).items() if r["success"]} for f in (start,imitation,end)]
        lost=wins[0]-wins[1]
        restored[label]={"lost_at_imitation":len(lost),"restored_by_rl":sorted(lost&wins[2])}
    return {"selected":selected,"weights":checks,"rl":rl,"restorations":restored}


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
