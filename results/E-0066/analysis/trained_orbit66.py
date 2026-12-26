"""Registered S04q for both actually trained D4 snapshots, independent of which D4 won."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actor66 import BlindView,read_model,sha
from common66 import RUNS,bank,env_for,read,setup,write
from gate66 import equivariance,synthetic

setup()
out=RUNS/"S04q";out.mkdir(exist_ok=False)
n=read(RUNS/"budget/result.json")["N"]
v=BlindView.observe(env_for(bank("fit")[0]).view)
report={}
for u in (n//2,n):
    p=RUNS/"S03t-G"/f"u-{u:05d}.pt"
    net,width=read_model(p);assert width==8
    rows,timing=equivariance(net,[*synthetic(),v])
    report[str(u)]=dict(weight=sha(p),checks=rows,max_error=max(q["logit"] for q in rows),
             max_probability_error=max(q["probability"] for q in rows),singleton_disagreements=sum(1 for q in rows if q["singleton"] and q["disagree"]))
write(out/"result.json",report)
