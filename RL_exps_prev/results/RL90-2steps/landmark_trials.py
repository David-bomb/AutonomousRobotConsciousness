"""Paired complete rollouts on preassigned training geometries with shared physical prefixes."""
import argparse
import json
import sys
from prepare_wave3 import HERE, ROOT, encode, put

sys.path.insert(0,str(HERE/"survey"))
from landmark_experts import options,scores,descriptors
from grouped_search import drive
from runtime import env_for


def main(count):
    bank=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    folder=HERE/"landmark-training"
    folder.mkdir(exist_ok=True)
    rows=[json.loads(s) for s in bank.read_bytes().splitlines()[9500:9500+count]]
    ids=list(range(len(options())))
    all_results=[]
    for i,r in enumerate(rows):
        env=env_for(r)
        v=env.view
        features=descriptors(v.memory,(v.position[0]+v.dx,v.position[1]+v.dy))
        drive(env,r,ids,"landmark",options(),scores,folder)
        results=[json.loads((folder/f'{r["name"]}.{k}.json').read_bytes()) for k in ids]
        assert all(t["geometry"]==r["geometry"] and len(bytes.fromhex(t["actions"]))==t["steps"] for t in results)
        all_results.append(dict(geometry=r["geometry"],features=features,
                                wins=[int(t["outcome"]=="SUCCESS") for t in results]))
        if (i+1)%25==0:print(i+1,flush=True)
    if count==300:
        put(folder/"fit.json",encode(all_results))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--count",type=int,default=300,choices=range(1,301),metavar="1..300")
    main(p.parse_args().count)
