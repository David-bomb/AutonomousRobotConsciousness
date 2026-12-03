"""At each real first divergence from the prior policy, compare both frozen forecasts with the two actual trips."""
import gzip
import json
from collections import Counter
import torch
from seq_banks import HERE,rows,put
from seq_data import level,step
import seq_features as F
from maze.environment import Environment
def endpoint(trip):
    hit=trip["second"]
    return dict(kind=hit["kind"] if hit and hit["status"]=="RUNNING" else trip["status"],step=hit["step"] if hit else trip["steps"],
                terminal=trip["status"])
def generate():
    torch.set_num_threads(1)
    both=json.loads((HERE/"both-physical.json").read_bytes());allcases=[];counts=Counter()
    relevant={c["name"]:c for c in both["cases"] if c["base"]=="contact"}
    for split in ("hold-1","hold-2"):
        with gzip.open(HERE/(split+"-public-forecasts.json.gz"),"rt",encoding="utf8") as f:logs={rec["name"]:rec for rec in json.load(f)}
        for r in rows(split):
            ex=relevant.get(r["name"])
            if ex is None:continue
            raw=json.loads((HERE/split/(r["name"]+".json")).read_bytes())["arms"];div=ex["divergence"];t=div["step"]
            item=logs[r["name"]]["states"][t];assert [item["position"],item["phase"]]==[div["position"],div["phase"]]
            old=raw["contact"];base=bytes.fromhex(old["actions"]);goal=endpoint(old);env=Environment(level(r),health_period=2);pair=(None,None);matched=True
            for j,a in enumerate(base[:goal["step"]]):
                if j>t and int(F.parent.reference(env.view,pair).argmax())!=a:matched=False
                pair,_=step(env,a)
            measured=[]
            for label,ac,tr,cert in (("previous",div["base"],old,matched),("long",div["candidate"],raw["long"],item["W9_suffix_long"])):
                o=item["forecasts"]["long"];fin=endpoint(tr)
                measured.append(dict(arm=label,action=ac,predicted_probabilities=o["event"][ac],predicted_reach=o["survive"][ac],
                    predicted_time=o["est_time"][ac],predicted_other_stock=o["stock_ticks"][ac],event=fin,
                    measured_time=fin["step"]-t,actual_continuation_matches_W9=cert))
            counts[ex["result"]]+=1;counts["both_follow_W9"]+=matched and item["W9_suffix_long"]
            allcases.append(dict(name=r["name"],geometry=r["geometry"],outcome=ex["result"],divergence=div,measured=measured))
            F.clear()
    put(HERE/"first-divergence-forecasts.json",dict(counts=counts,cases=allcases,probability_order=["F","R","SUCCESS","EMPTY","BROKEN","LIMIT"]))
if __name__=="__main__":generate()
