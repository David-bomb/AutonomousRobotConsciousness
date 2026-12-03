"""Replay selected prefixes via the original unmodified vector DLL and compare its returned teacher tail."""
from collections import Counter
import json
import sys
import numpy as np
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES
from goal_model import observed_input
from vector_rl import lib,observe,step


def main():
    counts=Counter();checked=[]
    for i in range(128):
        if len(checked)>=24:break
        path=SURVEY/"terminal-credit-data"/f"{i:05}.json"
        if not path.exists():raise RuntimeError(f"missing pilot {i}")
        fixture=json.loads(path.read_bytes())
        key=next((k for k,c in fixture["cases"].items() if c["tail"]),None)
        if key is None:continue
        c=fixture["cases"][key]
        original=json.loads((SURVEY/"sequential-return-data"/path.name).read_bytes())["leaves"][key]
        row=json.loads(source()[i]);grid=row["grid"]
        lib.vector_add("".join(grid).encode(),len(grid[0]),len(grid),row["fuel"],row["health"])
        lib.vector_audit_start(counts["worlds"]);counts["worlds"]+=1
        env=env_for(row);pair=None,None;done=False
        for j,a in enumerate(bytes.fromhex(original["actions"])[:c["prefix"]]):
            v=env.view;encoded,perm=observed_input(v,pair)
            image,legal,_=observe(1);assert np.array_equal(encoded,image)
            if not legal[0,perm[a]]:
                counts["prefix_contains_blocked_move"]+=1;break
            terminal,_,used=step([perm[a]]);actions=np.empty(20000,np.int32)
            n=lib.vector_audit_trace(actions,len(actions))
            assert n==used[0] and actions[0]==a
            env.step(MOVES[a]);pair=(v.fuel_distance,v.repair_distance)
            counts["prefix_actions"]+=1
            if j+1==c["prefix"]:
                assert n==1+len(bytes.fromhex(c["tail"]["actions"]))
                assert bytes(map(int,actions[1:n])).hex()==c["tail"]["actions"]
                assert (terminal[0]==1)==(c["tail"]["outcome"]=="SUCCESS")
                counts["identical_suffix_actions"]+=n-1;done=True
            else:assert n==1 and terminal[0]==0
        if done:checked.append(dict(index=i,key=key,geometry=row["geometry"]))
    assert len(checked)==24
    put(SURVEY/"terminal-credit-original-api.json",encode(dict(counts=counts,cases=checked,
        original=digest(SURVEY/"vector_stage.dll"),wrapper=digest(SURVEY/"credit_tail.dll"))))
    print(counts,flush=True)


if __name__=="__main__":main()
