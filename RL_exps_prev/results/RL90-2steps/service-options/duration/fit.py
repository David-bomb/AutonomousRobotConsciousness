from collections import Counter
from common import HERE,rows,restore,read,write,sha,proposal
from branches import ARMS
from model import features,fit,FEATURES
CUTS=(0,1,2,4,8)
MAPPING={0:"w9",1:"one",2:"two",4:"four",8:"eight"}
def materialize(stages):
    counts=Counter();examples=[];single=[];allcases=[]
    for i in stages:
        for row in rows(i):
            z=read(HERE/f"options-{i}"/(row["name"]+".json"))
            counts["maps"]+=1
            if not z["event"]:continue
            counts["branch_maps"]+=1
            trips={m:z["trips"][k] for m,k in z["chosen"].items()};ok={m:int(t["status"]=="SUCCESS") for m,t in trips.items()}
            counts["with_duration_change"]+=any(ok[k]!=ok["one"] for k in ("two","four","eight","to_f"))
            local=[];a1=[]
            for cut,sv,old,own in z["states"]:
                v=restore(sv);old=tuple(old);a,adv,supported=proposal(v,old)
                if own==a or not supported:continue
                ids=[MAPPING[b] for b in CUTS if b>cut]+["to_f"];base=ok[MAPPING[cut]]
                y=sum(ok[k] for k in ids)/len(ids)-base
                ex=dict(geometry=row["geometry"],name=row["name"],cut=cut,own=own,alternative=a,
                    x=features(v,old).tolist(),base=base,continuations=[ok[k] for k in ids],y=y)
                local.append(ex)
                if cut==0:a1.append(dict(ex,y=ok["one"]-base,continuations=[ok["one"]]))
            for items,target in ((local,examples),(a1,single)):
                for e in items:e["weight"]=1/len(items);target.append(e)
            allcases.append([row["name"],row["geometry"],ok])
    return counts,examples,single,allcases
def main():
    counts,examples,single,cases=materialize(range(104,114))
    qualify=counts["branch_maps"]>=40 and counts["with_duration_change"]>=4
    opt=dict(eligible=qualify,counts=counts,train_rows=len(examples),single_rows=len(single),files={str(i):sha(HERE/f"options-{i}.json") for i in range(104,114)})
    write(HERE/"training-rows.json",dict(full=examples,one=single,cases=cases))
    if qualify:
        heads={k:fit(single if k=="one" else examples,k) for k in ("all","one","no_repair")};write(HERE/"heads.json",dict(heads=heads,features=FEATURES))
        opt["heads"]=sha(HERE/"heads.json")
    write(HERE/"diagnostic-lock.json",opt);print("training criterion",counts,qualify,len(examples),flush=True)
if __name__=="__main__":main()
