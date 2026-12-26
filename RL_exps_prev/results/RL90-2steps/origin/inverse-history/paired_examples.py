"""Expose every new-bank policy divergence as a reproducible paired physical witness."""
import json
from banks import HERE,bank,save
from collect import environment
from history import evidence
from rank import ranked
from runtime_local import MOVES,previous,np
def main():
    name=json.loads((HERE/"freeze.json").read_bytes())["candidate"];witnesses=[]
    for split in ("first","second"):
        data={r["geometry"]:r for r in bank(split)}
        for row in map(json.loads,(HERE/("held-"+split+".jsonl")).read_bytes().splitlines()):
            b=row["runs"]["parent"];c=row["runs"][name]
            if not c["edits"]:continue
            r=data[row["geometry"]];e=environment(r);h=(None,None);n=c["edits"][0][0]
            assert b["actions"][:n]==c["actions"][:n] and b["actions"][n]!=c["actions"][n]
            for symbol in b["actions"][:n]:
                v=e.view;h=previous(v);e.step(MOVES[int(symbol)])
            v=e.view;ev=evidence(v,h);po=ranked(v,ev);p=int(ev[0][po.sum((1,2)).argmax(),0]);t=int(po.sum((0,2)).argmax());w=len(v.memory[0])
            desc=dict(geometry=row["geometry"],name=r["name"],bank=split,first_difference=n,
             observation=dict(position=v.position,fuel=v.fuel,health=v.health,F=v.fuel_distance,R=v.repair_distance,previous=h),
             true_start=e.level.start,true_stock=[r["fuel"],r["health"]],inferred_start=[p%w,p//w],inferred_t=t,
             parent_action=int(b["actions"][n]),candidate_action=int(c["actions"][n]),
             parent=dict(status=b["status"],steps=len(b["actions"]),first=b["first"]),
             candidate=dict(status=c["status"],steps=len(c["actions"]),first=c["first"]))
            witnesses.append(desc)
    save(HERE/"paired-witnesses.json",dict(n=len(witnesses),rows=witnesses));print("paired witnesses",len(witnesses),flush=True)
if __name__=="__main__":main()
