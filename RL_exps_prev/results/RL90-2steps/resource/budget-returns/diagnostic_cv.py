"""Isolate label augmentation with identical ridge heads and geometry-held folds."""
from collections import Counter
import json
from banks import HERE,write
from fit import datasets
from model import extend,ridge,np

def main():
    meta=json.loads((HERE/"model.json.fit.json").read_bytes())
    records=[json.loads((HERE/"fit"/f).read_bytes()) for f in meta["files"]]
    keys=json.loads((HERE/"feature-schema.json").read_bytes());out={}
    for fold in range(4):
        held=[r for r in records if int(r["geometry"][:8],16)%4==fold]
        train=[r for r in records if int(r["geometry"][:8],16)%4!=fold]
        ds=datasets(train)
        for family,batch in ds.items():
            x=extend(batch["x"],keys);y=np.asarray(batch["y"]);w=np.asarray(batch["w"])*(1+1.5*y.sum(1))
            mu=np.median(x,0);sd=np.maximum(.18,x.std(0))
            beta=ridge(np.clip((x-mu)/sd,-3,3),y,w,max(15.,.15*len(set(batch["geo"]))))
            for r in held:
                if not r["budgets"]:continue
                b=r["budgets"][0];own=b["base"];own_ok=b["trips"][str(own)]["outcome"]=="SUCCESS"
                scores={}
                for a,raw in b["features"].items():
                    if int(a)==own:continue
                    z=np.clip((extend(raw,keys)[0]-mu)/sd,-3,3)
                    win,loss=np.clip(np.r_[1.,z]@beta,0,1)
                    scores[int(a)]=win-1.1*loss
                a=max(scores,key=scores.get)
                for gate in (.055,.13):
                    name=f"{family}/{gate}"
                    rec=out.setdefault(name,Counter());rec["maps"]+=1
                    take=a if scores[a]>gate else own
                    ok=b["trips"][str(take)]["outcome"]=="SUCCESS"
                    rec["switches"]+=take!=own;rec["wins"]+=ok and not own_ok
                    rec["losses"]+=own_ok and not ok;rec["finishes"]+=ok
    write(HERE/"cv-ridge.json",dict(folds=4,split="int(first eight geometry hash digits,16) modulo 4",
        method="Identical return-difference ridge per training label family; predict held geometries at native stock using saved full physical action returns. No configurations selected here.",results=out))
if __name__=="__main__":main()
