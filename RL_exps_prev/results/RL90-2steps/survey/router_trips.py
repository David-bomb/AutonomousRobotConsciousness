"""Collect physical returns for each fixed movement policy, sharing identical physical prefixes."""
import argparse
import json
import torch
from clone_wave4 import HERE,SOURCE,env_for
from grouped_search import drive
from landmark_router import expert,signature,late_scores,correction


def score(v,pair,index):
    end=late_scores(v,pair,1)
    if end is not None:return correction().adjust(v,pair,end,True),True
    return expert(v,pair,index),False


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();assert 0<=a.begin<a.end<=1600
    torch.set_num_threads(1);raw=SOURCE.read_bytes().splitlines();folder=HERE/"router-trips";folder.mkdir(exist_ok=True)
    for i in range(a.begin,a.end):
        row=json.loads(raw[i]);target=folder/f"{i:05}.json"
        if target.exists():continue
        env=env_for(row);features=signature(env.view)
        drive(env,row,range(6),"router",range(6),score,folder)
        arms=[json.loads((folder/(row["name"]+f".{k}.json")).read_bytes()) for k in range(6)]
        result=dict(geometry=row["geometry"],features=features,arms=[s["outcome"] for s in arms])
        if i<600:
            base=json.loads((HERE/"late-opportunity-data"/target.name).read_bytes())["base"]
            assert base["actions"]==arms[0]["actions"] and base["outcome"]==arms[0]["outcome"]
        tmp=target.with_suffix(".partial")
        tmp.write_text(json.dumps(result,separators=(",",":")),encoding="utf8");tmp.replace(target)
        if (i+1-a.begin)%50==0:print(i+1,flush=True)
