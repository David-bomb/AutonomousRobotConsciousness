"""Derive the E60 proposed names from the public T01 role registry without opening exact labels."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
src=Path("C:/Users/David/University/Diplom/results/E-0047/runs/J01/split.json")
data=src.read_bytes()
assert hashlib.sha256(data).hexdigest()=="3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a"
groups=defaultdict(list)
for name,role in json.loads(data).items():
    if role=="fit":
        groups[name.split("-")[-2]].append(name)
assert len(groups)==10 and all(len(g)==720 for g in groups.values())
def key(n):
    return hashlib.sha256(("60001/"+n).encode()).digest()
groups={f:sorted(g,key=key) for f,g in groups.items()}
proposal={}
index={}
for tag,(a,b) in dict(train=(0,240),cal=(240,255),rl=(255,275)).items():
    names=[groups[f][i] for i in range(a,b) for f in sorted(groups)]
    proposal[tag]=names
    index[tag]=dict(n=len(names),sha256=hashlib.sha256(("\n".join(names)+"\n").encode()).hexdigest())
assert len(set(sum(proposal.values(),[])))==2750
out=Path(__file__).with_name("e60-proposed-names.json")
out.write_text(json.dumps(proposal,indent=2),encoding="utf-8")
print(index)
