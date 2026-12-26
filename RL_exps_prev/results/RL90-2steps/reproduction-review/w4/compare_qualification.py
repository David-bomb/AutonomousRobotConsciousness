"""Paired comparison of the two independently evaluated policies on all 500 qualification starts."""
from collections import Counter
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def main():
    left=HERE/"computed/evaluation";right=HERE/"retrained/evaluation";table={};changed=[]
    for tag in ("dev","A","B","C","D"):
        pairs=sorted(right.glob(tag+".*.json"));assert len(pairs)==100
        counters=Counter()
        for path in pairs:
            a=json.loads((left/path.name).read_bytes());b=json.loads(path.read_bytes())
            assert all(a[k]==b[k] for k in ("split","name","geometry","initial"))
            u=a["final"]["outcome"]=="SUCCESS";v=b["final"]["outcome"]=="SUCCESS"
            same=a["actions"]==b["actions"]
            counters.update(maps=1,old_success=u,new_success=v,gain=v and not u,loss=u and not v,same_actions=same,old_steps=a["final"]["steps"],new_steps=b["final"]["steps"])
            if not same:
                x=bytes.fromhex(a["actions"]);y=bytes.fromhex(b["actions"])
                i=next((i for i,(j,k) in enumerate(zip(x,y),1) if j!=k),min(len(x),len(y))+1)
                changed.append(dict(split=tag,name=a["name"],geometry=a["geometry"],first_different_action=i,
                                    old=a["final"],new=b["final"]))
        table[tag]=dict(counters)
    (HERE/"qualification-pairs.json").write_text(json.dumps(dict(banks=table,changed=changed),indent=2),encoding="utf8")
    print(table)
if __name__=="__main__":main()

