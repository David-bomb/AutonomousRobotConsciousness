"""Audit E59 sampled T01 command strings and the first update on its recorded observation panel."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from repeat_causal import ROOT, sha, load, lines, save
from audit_ffp import physical
exp=ROOT/"results/E-0059";run=exp/"runs"
sys.path[:0]=[str(exp),str(ROOT/"results/E-0018"),str(ROOT)]
from metric import Encoder,Model,MODES
from policy import MOVES,BlindView
from maze.environment import Environment
from maze.levels import Level

torch.set_num_threads(1)
src=ROOT/"results/E-0020/train-t01/train.jsonl"
assert sha(src)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
rows=lines(src)
split=load(run/"M-LOCK/split.json")["rl"]
rng=np.random.default_rng(59004)
before,after=Model().eval(),Model().eval()
state=torch.load(run/"M03/frozen.pt",map_location="cpu",weights_only=True)
c=torch.load(run/"M04p/resume.pt",map_location="cpu",weights_only=True)
assert c["u"]==1
before.load_state_dict(state);after.load_state_dict(c["net"])
assert all(torch.equal(state[k],c["net"][k]) for k in state if k.startswith("cost."))
mode=MODES[int(before.variant)];assert mode==MODES[int(after.variant)]
enc=Encoder(before,mode)
data=[];logs=[]
for stage in ("M04p","M04t"):
    data+=lines(run/stage/"episodes.jsonl");logs+=lines(run/stage/"updates.jsonl")
assert len(logs)==32 and len(data)==384
stats=Counter();names=set();max_p=0.
with torch.inference_mode():
    for batch in range(32):
        assert logs[batch]["update"]==batch+1
        for j,i in enumerate(rng.choice(split,12,replace=False)):
            row=rows[int(i)];names.add(row["name"])
            r=data[12*batch+j];assert r["update"]==batch+1
            sampled,control=r["sampled"],r["baseline"]
            for seq in (sampled,control):
                physical(row,seq)
                assert abs(seq["reward"]-(seq["success"]-.001*min(seq["steps"],150)))<1e-10
                stats["commands"]+=seq["steps"]
            assert abs(sampled["reward"]-control["reward"]-r["advantage"])<1e-10
            assert abs(r["advantage"]-logs[batch]["advantages"][j])<1e-10
            stats["gains"]+=sampled["success"]>control["success"];stats["losses"]+=sampled["success"]<control["success"]
            if batch==0:
                e=Environment(Level.parse("\n".join([row["name"],f"{row['fuel']} {row['health']}",*row["grid"]])))
                xs=[];ps=[]
                for action in sampled["moves"][:16]:
                    x,p=enc.encode(BlindView.observe(e.view));xs.append(x);ps.append(p);e.step(MOVES[int(action)])
                x,p=torch.from_numpy(np.stack(xs)),torch.from_numpy(np.stack(ps))
                p0=(before(x,p)/.7).softmax(-1);p1=(after(x,p)/.7).softmax(-1)
                max_p=max(max_p,(p1-p0).abs().max().item())
    dw=max((p-q).abs().max().item() for p,q in zip(before.route.parameters(),after.route.parameters()))
assert abs(max_p-logs[0]["physical_probabilities"])<3e-6 and abs(dw-logs[0]["weights"])<1e-7
out=dict(pairs=len(data),unique_maps=len(names),counts=stats,first_update=dict(weight=dw,physical=max_p),script=sha(Path(__file__)))
save(exp/"evaluation/m04-independent.json",out)
print(out)
