"""Counterfactual cost of choosing a different first action, followed by frozen wave9."""
import argparse
import json
import torch
from grouped_search import clone
from late_opportunities import HERE,SOURCE,MOVES,env_for,follow,parent,output as prior
from maze.grid import destination

OUT=HERE/"initial-branches"


def main(begin,end):
    torch.set_num_threads(1)
    rows=SOURCE.read_bytes().splitlines()
    OUT.mkdir(exist_ok=True)
    for i in range(begin,end):
        dst=OUT/f"{i:05}.json"
        if dst.exists():continue
        row=json.loads(rows[i]);env=env_for(row);v=env.view
        old=json.loads((prior/dst.name).read_bytes())
        assert old["geometry"]==row["geometry"]
        original=bytes.fromhex(old["base"]["actions"])[0]
        own=int(parent().adjust(v,(None,None)).argmax())
        assert own==original
        runs={a:(old["base"] if a==own else follow(clone(env),(None,None),a))
              for a,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None}
        payload=dict(index=i,geometry=row["geometry"],tier=row["tier"],family=row["family"],original=own,runs=runs)
        tmp=dst.with_suffix(".partial")
        tmp.write_text(json.dumps(payload,separators=(",",":")),encoding="utf8");tmp.replace(dst)
        if (i+1-begin)%30==0:print(i+1,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    args=p.parse_args();assert 0<=args.begin<args.end<=600;main(args.begin,args.end)
