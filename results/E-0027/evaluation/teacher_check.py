"""Проверка удержанных карт и физической головы из сохранённых тензоров Q01; без поездок."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch.nn.functional import linear

here=Path(__file__).resolve().parent
arm=here.parent
r=arm/"runs"
data=np.load(r/"Q01/hold.npz",allow_pickle=False)
split=json.loads((r/"Q01/split.json").read_bytes())
shards=arm.parent/"E-0020/vision/runs/J01t"
records={}
for name,digest in split["shards"].items():
    raw=(shards/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest
    for v in json.loads(raw):
        if v["family"] in {"chambers","islands"}: records[v["name"]]=v["family"]
assert len(records)==200
rank=lambda n:hashlib.sha256(("27001:"+n).encode()).hexdigest()
expected={n for f in ("chambers","islands") for n in sorted((n for n in records if records[n]==f),key=rank)[:10]}
assert set(split["hold"])==expected and set(split["fit"])==set(records)-expected and set(data["case"])<=expected
x,b,mask,correct,old=[torch.from_numpy(data[k]) for k in ("x","b","m","y","old")]
ix=torch.arange(len(x))
base=int(correct[ix,old].sum())
reachable=(correct&mask).any(-1)
out=[]
for epoch in (2,4,8):
    net=torch.load(r/"Q02T"/f"e{epoch}.pt",weights_only=True,map_location="cpu")
    batch=x
    for i in [0,2,4]:
        batch=linear(batch,net[f"net.{i}.weight"],net[f"net.{i}.bias"])
        if i!=4:
            batch=batch.tanh()
    values=(batch.squeeze(-1)+b).masked_fill(~mask,-1e4)
    prob=values.softmax(-1)
    nll=float(-(prob[reachable]*correct[reachable]).sum(-1).log().mean())
    out.append(dict(epoch=epoch,correct=int(correct[ix,values.argmax(-1)].sum()),nll=nll))
selected=max(out,key=lambda v:(v["correct"],-v["nll"],-v["epoch"]))
author=json.loads((r/"Q02T/selected.json").read_bytes())
assert selected["epoch"]==author["epoch"] and selected["correct"]==author["correct"] and abs(selected["nll"]-author["nll"])<1e-5
summary=dict(n=len(x),acceptable=int(reachable.sum()),base=base,held_maps=len(expected),fitted_maps=len(split["fit"]),
             checkpoints=out,selected=selected["epoch"],panel_sha256=hashlib.sha256((r/"Q01/hold.npz").read_bytes()).hexdigest())
print(summary)
(here/"teacher-check.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")

