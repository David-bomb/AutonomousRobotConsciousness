"""Test the frozen landmark selector and the baseline on two preassigned training hundreds."""
import json
import sys
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put
from fit_landmarks import choose
import numpy as np

sys.path.insert(0,str(SURVEY))
from landmark_experts import descriptors, options, scores
from grouped_search import drive
from runtime import env_for


def main():
    spec=HERE/"landmark-frozen.json"
    selection=json.loads(spec.read_bytes())
    assert digest(SURVEY/"landmark_experts.py")==selection["source"]
    out=HERE/"landmark-confirmation"
    out.mkdir(exist_ok=True)
    bank=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    results=[]
    for i in range(10400,10600):
        row=json.loads(bank[i])
        env=env_for(row);v=env.view
        feats=descriptors(v.memory,(v.position[0]+v.dx,v.position[1]+v.dy))
        idx=int(choose(np.array([feats]),selection["rule"])[0])
        ids=[0,idx] if idx else [0]
        drive(env,row,ids,"landmark",options(),scores,out)
        states=[json.loads((out/f'{row["name"]}.{k}.json').read_bytes()) for k in (0,idx)]
        assert all(t["geometry"]==row["geometry"] and len(bytes.fromhex(t["actions"]))==t["steps"] for t in states)
        results.append([row["geometry"],idx,int(states[0]["outcome"]=="SUCCESS"),int(states[1]["outcome"]=="SUCCESS")])
        if (i+1)%25==0:print(i-10400+1,flush=True)
    blocks=[]
    for start in (0,100):
        outcomes=np.array([r[2:] for r in results[start:start+100]])
        different=outcomes[:,1]-outcomes[:,0]
        blocks.append(dict(wave4=int(outcomes[:,0].sum()),candidate=int(outcomes[:,1].sum()),rescued=int((different>0).sum()),
                           lost=int((different<0).sum()),gain=int(different.sum())))
    gains=[r["gain"] for r in blocks]
    report=dict(selection=digest(spec),blocks=blocks,qualified=min(gains)>=0 and sum(gains)>=4,episodes=results)
    put(out/"decision.json",encode(report))
    print(blocks,report["qualified"],flush=True)


if __name__=="__main__":main()
