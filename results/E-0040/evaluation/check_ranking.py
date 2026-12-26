"""Reproduce the registered strict-excess diagnostic from saved train features and weights."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
RUN=BRANCH/"runs"
sys.path[:0]=[str(BRANCH),str(BRANCH.parent/"E-0018"),str(BRANCH.parents[1])]
from policy_impl import Model


def main():
    torch.set_num_threads(1)
    weights=RUN/"frozen.pt"
    assert sha256(weights.read_bytes()).hexdigest()=="0298990c53bd7da4b1293727e698550d00cdedad79a096e0faee1621fdecf487"
    net=Model().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    report={}
    original=json.loads((RUN/"PH04-selected-ranking.json").read_bytes())
    with torch.inference_mode():
        for bank in ("T00","T01"):
            with np.load(RUN/f"PH01-{bank}-diagnostic.npz",allow_pickle=False) as data:
                x=data["features"]
                labels=data["labels"].astype(bool)
            predicted=np.concatenate([net.ranking(torch.from_numpy(part)).argmax(-1).numpy() for part in np.array_split(x,11)])
            optimistic=np.where(x[...,0]>.5,-x[...,4],-10000.).argmax(-1)
            with np.load(RUN/f"PH04-selected-{bank}-predictions.npz",allow_pickle=False) as ref:
                assert np.array_equal(predicted,ref["prediction"]) and np.array_equal(optimistic,ref["optimistic"])
            mask=labels.any(-1) & (x[...,3]>0).any(-1)
            index=np.indices(predicted.shape)
            p=labels[index[0],index[1],predicted][mask]
            b=labels[index[0],index[1],optimistic][mask]
            expected=original[bank]["excess-FR"]
            n=int(mask.sum())
            score,base=int(p.sum()),int(b.sum())
            assert (score,base,n)==(expected["hit"],expected["prior"],expected["n"])
            report[bank]=dict(held_maps=80,queries=n,correct=score,optimistic_correct=base,
                              delta_percentage_points=100*(score-base)/n,
                              all_saved_predictions_matched=int(predicted.size))
    with (HERE/"ranking-repeat.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(report)


if __name__=="__main__":
    main()
