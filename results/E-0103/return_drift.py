"""После подгонки возвратов сравнить решения на одной выборке реально встреченных наблюдений."""
from hashlib import blake2b
from pathlib import Path
import random

import numpy as np
import torch

from frontier_data import FOLDER
from maze.grid import destination
from policy_impl import MOVES, Navigator
from protocol import DONORS, HERE, course, digest, read
from return_pretraining import ARMS, OUT, STEPS, load_states


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data=load_states()
    def fingerprint(i):
        h=blake2b(digest_size=16)
        for field in ("grids","geometry","local"):
            h.update(data[field][i].tobytes())
        return h.digest()
    unique={}
    original_support={}
    augmented_support={}
    for i,flag in enumerate(data["augmented"]):
        h=fingerprint(i)
        if not flag:
            unique.setdefault(h,i)
        support=augmented_support if flag else original_support
        support[h]=support.get(h,0)|(1<<int(data["action"][i]))
    choices=random.Random(103228).sample(sorted(unique),2048)
    idx=np.array([unique[h] for h in choices],dtype=np.int32)
    course.register(OUT/"drift-sample.json",dict(data=digest(OUT/"data.json"),indices=idx.tolist(),
             rule="2048 unique encoded native-goal train observations. Support means action appeared under the identical full encoded blind view."))
    known=np.array([original_support[h] for h in choices],dtype=np.int32)
    combined=np.array([original_support[h]|augmented_support.get(h,0) for h in choices],dtype=np.int32)
    ids=read(OUT/"data-registration.json")["parents"]
    layout={r["task_id"]:tuple(r["grid"]) for r in read(FOLDER/"train.json")["native"]}
    nets={"donor":DONORS["grpo"]}
    for arm in ARMS:
        for step in STEPS:
            nets[f"{arm}-{step}"]=OUT/"models"/arm/str(step)/"weights.pt"
    results={}
    base=None
    for name,file in nets.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["state"])
        acts=[]
        for s in range(0,len(idx),32):
            part=idx[s:s+32]
            logits=net(torch.from_numpy(data["grids"][part]),torch.from_numpy(data["geometry"][part]).long(),torch.from_numpy(data["local"][part]))
            acts.extend(logits.argmax(1).tolist())
        act=np.asarray(acts,dtype=np.int32)
        if base is None:
            base=act
        bumps=0
        for i,a in zip(idx,acts,strict=True):
            x,y=(int(v) for v in data["geometry"][i][:2])
            grid=layout[ids[int(data["parent"][i])]]
            bumps+=int(destination(grid,(x,y),MOVES[a]) is None)
        mask=combined if name.startswith("achieved") else known
        results[name]=dict(weights=digest(file),same_as_donor=int((act==base).sum()),bump=bumps,
            unsupported_in_own_data=int(np.count_nonzero((mask&(1<<act))==0)))
    course.register(OUT/"drift-result.json",dict(sample=digest(OUT/"drift-sample.json"),n=len(idx),results=results,script=digest(Path(__file__))))
    print({k:(v["same_as_donor"],v["bump"],v["unsupported_in_own_data"]) for k,v in results.items()},flush=True)


if __name__=="__main__":
    main()
