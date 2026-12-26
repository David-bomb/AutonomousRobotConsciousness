from collections import Counter,defaultdict
from math import comb
import json
import numpy as np
from pair_common import HERE,read,write
from paired import MODES

def main():
    allrows={};exposure={};rng=np.random.default_rng(348101)
    for stage in ("hold-1","hold-2"):
        rows=[];c=Counter();quant=defaultdict(list)
        for line in (HERE/(stage+".jsonl")).read_bytes().splitlines():
            row=json.loads(line);rec=read(HERE/("trips-"+stage)/(row["name"]+".json"))
            trips={m:rec["routes"][h] for m,h in rec["chosen"].items()};rows.append((row,trips));base=trips["wave9"]
            c["native_maps_with_proposal"]+=bool(base["offers"]);c["native_applicable_steps"]+=base["applicable"]
            for e in base["offers"]:
                c["native_proposals"]+=1;s=read(HERE/("observations-"+stage)/(e["key"]+".json"))
                for m in MODES[1:]:
                    f=s["fields"][m];c[m+"/supported"]+=f["worlds"]>0;c[m+"/accepted"]+=f["selected"]!=s["own"];quant[m].append(f["worlds"])
        allrows[stage]=rows;exposure[stage]=dict(counts=c,support_quantiles={k:np.quantile(v,[0,.5,1]).tolist() for k,v in quant.items()})
    pairs={}
    for left in MODES[1:]:
        for right in MODES:
            if left==right:continue
            per={};both=[]
            for stage,rows in allrows.items():
                items=[]
                for row,trips in rows:
                    a,b=trips[left],trips[right];net=int(a["outcome"]=="SUCCESS")-int(b["outcome"]=="SUCCESS")
                    items.append((row["name"],stage+row["tier"],net,int(bool(a["first"]))-int(bool(b["first"])),int(a["both"])-int(b["both"]),a["actions"]!=b["actions"]))
                both.extend(items);per[stage]=items
            per["both"]=both;res={}
            for stage,items in per.items():
                groups=defaultdict(list);w=[];l=[];c=Counter()
                for name,tag,d,v,f,diff in items:
                    if d==1:w.append(name)
                    elif d==-1:l.append(name)
                    groups[tag].append(d);c["different"]+=diff;c["first_service_delta"]+=v;c["both_services_delta"]+=f
                n=len(w)+len(l);boot=sum(rng.choice(x,(5000,len(x)),replace=True).sum(1) for x in groups.values())
                res[stage]=dict(gains=w,losses=l,net=len(w)-len(l),counts=c,
                    exact_sign_p=min(1.,2*sum(comb(n,j) for j in range(min(len(w),len(l))+1))/(2**n)) if n else 1.,
                    stratified_net_95=np.quantile(boot,[.025,.975]).tolist())
            pairs[left+"|"+right]=res
    p=pairs["policy|wave9"];qualified=p["both"]["net"]>=4 and min(p["hold-1"]["net"],p["hold-2"]["net"])>=0
    write(HERE/"comparison.json",dict(pairs=pairs,native_offer_exposure=exposure,qualified=qualified,primary="policy",threshold=.10,minimum=1))
    print("primary",p["both"],"qualified",qualified,flush=True)
if __name__=="__main__":main()
