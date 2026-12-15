import json
import os
from collections import Counter
from argparse import ArgumentParser
for library_threads in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[library_threads]="1"
from banks import HERE,write,sha
from model import np,train,fit_neighbors
from neural import train_network

FAMILIES=("point","augmented","robust")

def datasets(records):
    data={family:{"x":[],"y":[],"w":[],"geo":[]} for family in FAMILIES}
    def add(name,x,y,w,geo):
        d=data[name];d["x"].append(x);d["y"].append(y);d["w"].append(w);d["geo"].append(geo)
    for r in records:
        banks=r["budgets"]
        if not banks:continue
        for i,cur in enumerate(banks):
            own=str(cur["base"]);n=len(cur["trips"])-1
            df,dh=cur["delta"]
            # Nearer measurements are weighted more; no monotonic constraint is imposed.
            d=np.array([abs(df-b["delta"][0])/2.5+abs(dh-b["delta"][1])/1.35 for b in banks])
            kernel=np.exp(-d);kernel/=kernel.sum()
            for a,x in cur["features"].items():
                if a==own:continue
                delta=np.array([int(b["trips"][a]["outcome"]=="SUCCESS")-
                                int(b["trips"][own]["outcome"]=="SUCCESS") for b in banks])
                truth=np.column_stack((delta>0,delta<0)).astype(float)
                if i==0:add("point",x,truth[i],1/n,r["geometry"])
                add("augmented",x,truth[i],1/(n*len(banks)),r["geometry"])
                add("robust",x,kernel@truth,1/(n*len(banks)),r["geometry"])
    return data

def main():
    p=ArgumentParser();p.add_argument("--out",default="model.json");args=p.parse_args()
    files=sorted((HERE/"fit").glob("*.json"));rs=[json.loads(f.read_bytes()) for f in files]
    keys=json.loads((HERE/"feature-schema.json").read_bytes())
    d=datasets(rs);models={};details={}
    for i,name in enumerate(FAMILIES):
        batch=d[name]
        models[name]=train(batch["x"],batch["y"],batch["w"],batch["geo"],keys,7371+i)
        y=np.asarray(batch["y"])
        details[name]=dict(rows=len(y),maps=len(set(batch["geo"])),positive_rows=int((y[:,0]>0).sum()),
                           negative_rows=int((y[:,1]>0).sum()),positive_mass=float(y[:,0].sum()),
                           negative_mass=float(y[:,1].sum()))
    robust=d["robust"];x=np.asarray(robust["x"])
    margin=np.minimum(x[:,keys.index("fuel-slack")],x[:,keys.index("repair-slack")])
    keep=margin<=6
    if len(set(np.asarray(robust["geo"])[keep]))>=4:
        weight=np.asarray(robust["w"])[keep]*np.where(margin[keep]<=2,2.,1.)
        models["critical"]=train(x[keep],np.asarray(robust["y"])[keep],weight,np.asarray(robust["geo"])[keep],keys,7417)
    else:models["critical"]=models["robust"]
    details["critical"]=dict(rows=int(keep.sum()),maps=len(set(np.asarray(robust["geo"])[keep])))
    heads={name:train_network(rs,keys,augmented) for name,augmented in (("state-native",False),("state-aug",True))}
    details["absolute_heads"]={k:dict(states=v["observations"],rank_pairs=v["rank_pairs"]) for k,v in heads.items()}
    write(HERE/args.out,dict(keys=keys,models=models,nearest=fit_neighbors(rs,keys),absolute=heads))
    write(HERE/(args.out+".fit.json"),dict(families=details,files=[p.name for p in files],
            hashes={p.name:sha(p) for p in files}))
    print(details,flush=True)
if __name__=="__main__":main()
