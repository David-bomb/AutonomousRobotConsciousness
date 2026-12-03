"""N01 diagnostic. Reuse its fixed dev panel; the evaluator alone identifies forks."""
import json

import numpy as np
from scipy import ndimage
import torch

from runtime import HERE, bank, restore, sha
from geometry_fit import Scenes


def main():
    out = HERE / "runs/N01"
    path = out / "geometry.pt"
    torch.set_num_threads(1)
    net = restore(path).eval()
    dev = Scenes(bank("dev"))
    rng = np.random.default_rng(20472)
    counts = {}
    example = {}
    total_cells = 0
    with torch.inference_mode():
        for i, row in enumerate(dev.rows):
            family = row["family"]
            for j in range(4):
                x,y,valid = dev.sample(i,rng,False)
                total_cells += valid.sum()
                if family not in ("trees","mazes"):
                    continue
                degree = ndimage.convolve(y,np.array([[0,1,0],[1,0,1],[0,1,0]]),mode="constant")
                fork = (y == 1) & (degree >= 3)
                around = ndimage.maximum_filter(fork, size=3, mode="constant")
                prob = net.roads(torch.from_numpy(x)[None]).sigmoid()[0].numpy()
                for label,selected in (("near_fork",valid & around),("elsewhere",valid & ~around)):
                    key = f"{family}/{label}"
                    acc = counts.setdefault(key,dict(cells=0, squared_error=0., confident=0,
                        wrong=0,confidence_sum=0.,false_road=0,false_wall=0))
                    confident = selected & ((prob>=.75)|(prob<=.25))
                    wrong_road = confident & (prob>=.75) & (y==0)
                    wrong_wall = confident & (prob<=.25) & (y==1)
                    wrong = wrong_road | wrong_wall
                    acc["cells"] += int(selected.sum())
                    acc["squared_error"] += float(np.square(prob-y)[selected].sum())
                    acc["confident"] += int(confident.sum())
                    acc["confidence_sum"] += float(np.maximum(prob,1-prob)[confident].sum())
                    acc["wrong"] += int(wrong.sum())
                    acc["false_road"] += int(wrong_road.sum())
                    acc["false_wall"] += int(wrong_wall.sum())
                    if key not in example and wrong.any():
                        cy,cx = np.argwhere(wrong)[0]
                        example[key] = dict(map=row["name"],snapshot=j,x=int(cx),y=int(cy),
                                            p=float(prob[cy,cx]),road=int(y[cy,cx]))
    expected = json.loads((out/"brier.jsonl").read_text().splitlines()[-1])["all"]["cells"]
    assert int(total_cells)==expected
    for acc in counts.values():
        confident = acc["confident"]
        acc["brier"] = acc["squared_error"] / acc["cells"]
        acc["accuracy_when_confident"] = 1-acc["wrong"]/confident if confident else None
        acc["mean_confidence"] = acc["confidence_sum"]/confident if confident else None
    report = dict(weights_sha256=sha(path), panel_seed=20472, panel_cells=int(total_cells),
                  counts=counts,examples=example)
    (out/"fork-diagnostic.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()

