from collections import Counter,defaultdict
from math import comb
import json
import numpy as np
from common import HERE,read,write,restore,q9
from evidence import MODES
from controller import CONFIG,choose

def main():
    freeze=read(HERE/"freeze.json");primary=freeze["primary"];gate=primary.split("/")[1];pairs={(primary,"wave9")}
    for name in (gate,"clock","returns-light"):
        for comp in ("wave9","raw/"+name,"origin/"+name,"scan/"+name):pairs.add(("policy/"+name,comp))
    physical={};rng=np.random.default_rng(197203);trips={}
    for stage in ("hold-1","hold-2"):
        trips[stage]=[]
        for raw in (HERE/(stage+".jsonl")).read_bytes().splitlines():
            row=json.loads(raw);z=read(HERE/("trips-"+stage)/(row["name"]+".json"))
            trips[stage].append((row,{m:z["routes"][k] for m,k in z["chosen"].items()}))
    for left,right in sorted(pairs):
        stages={};combined=[]
        for stage,data in trips.items():
            obs=[]
            for row,d in data:
                a,b=d[left],d[right];v=int(a["outcome"]=="SUCCESS")-int(b["outcome"]=="SUCCESS")
                obs.append([row["name"],stage+row["tier"],v,int(bool(a["first"]))-int(bool(b["first"])),int(a["both"])-int(b["both"]),a["actions"]!=b["actions"]])
            stages[stage]=obs;combined+=obs
        stages["combined"]=combined;out={}
        for stage,obs in stages.items():
            groups=defaultdict(list);g=[];l=[];c=Counter()
            for name,stratum,delta,first,both,changed in obs:
                groups[stratum].append(delta);c["changed"]+=changed;c["first_delta"]+=first;c["both_delta"]+=both
                if delta==1:g.append(name)
                elif delta==-1:l.append(name)
            n=len(g)+len(l);samples=sum(rng.choice(x,(4000,len(x)),replace=True).sum(1) for x in groups.values())
            out[stage]=dict(counts=c,net=len(g)-len(l),gains=g,losses=l,sign_p=min(1.,2*sum(comb(n,i) for i in range(min(len(g),len(l))+1))/(2**n)) if n else 1.,
                            stratified_net_interval=np.quantile(samples,[.025,.975]).tolist())
        physical[left+"|"+right]=out
    from panel_scores import main as score_panel
    if not (HERE/"service-panel-scores.json").exists():score_panel()
    panel=read(HERE/"service-panel-scores.json")
    write(HERE/"comparison.json",dict(primary=primary,physical=physical,panel=panel["methods"],panel_examples=panel["cases"]))
    print("primary",primary,physical[primary+"|wave9"]["combined"],flush=True)
if __name__=="__main__":main()
