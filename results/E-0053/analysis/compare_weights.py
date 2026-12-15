"""Проверка заморозки по исходным байтам каждого тензора, включая Spatial.overview."""
from pathlib import Path
import json
import torch

folder = Path("C:/Users/David/University/Diplom/results/E-0053")
runs = folder / "runs"
n = int(json.loads((folder/"budget.json").read_text())["N"])
base = torch.load(runs/"P00/initial.pt",map_location="cpu",weights_only=True)
evidence = {}
for arm in "AB":
    for phase,k in (("P02",16),("P03",n//2),("P03",n)):
        net = torch.load(runs/f"{phase}{arm}"/f"u-{k:05d}.pt",map_location="cpu",weights_only=True)
        assert base.keys()==net.keys()
        groups = {}
        for name,value in base.items():
            same = value.numpy().tobytes() == net[name].numpy().tobytes()
            delta = (value-net[name]).abs().max().item()
            groups[name] = dict(identical=same,max_absolute=delta)
            trainable_head = name.startswith(("spatial.point.","spatial.direct.","gate."))
            if arm=="B" and not trainable_head and not same:
                raise ValueError(f"{name} changed with frozen representation")
        evidence[f"{phase}{arm}-{k}"] = groups
(runs/"P04/layer-deltas.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
