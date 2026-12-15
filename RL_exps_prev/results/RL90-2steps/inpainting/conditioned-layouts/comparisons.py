from collections import Counter,defaultdict
from math import comb
from common import HERE,read,write
import json
import numpy as np

def exact(gains,losses):
    n=gains+losses
    return min(1.,2*sum(comb(n,j) for j in range(min(gains,losses)+1))/(2**n)) if n else 1.

def main():
    rng=np.random.default_rng(782391);physical={};primary=read(HERE/"freeze.json")["primary"];gate=primary.split("/")[1]
    match=[(primary,"wave9"),(primary,"independent/"+gate),(primary,"procedural/"+gate)]
    for k in ("early-time","early-returns"):
        match.extend([("joint/"+k,z) for z in ("wave9","independent/"+k,"procedural/"+k)])
    for left,right in sorted(set(match)):
        stages={};pool=[]
        for stage in ("hold-1","hold-2"):
            rows=[json.loads(l) for l in (HERE/(stage+".jsonl")).read_bytes().splitlines()];data=[]
            for r in rows:
                record=read(HERE/("trips-"+stage)/(r["name"]+".json"))
                a,b=(record["routes"][record["chosen"][x]] for x in (left,right));diff=int(a["outcome"]=="SUCCESS")-int(b["outcome"]=="SUCCESS")
                data.append((stage+"-"+r["tier"],diff,a["actions"]!=b["actions"]))
            stages[stage]=data;pool.extend(data)
        stages["both"]=pool;out={}
        for stage,rows in stages.items():
            w=sum(d==1 for _,d,_ in rows);l=sum(d==-1 for _,d,_ in rows);groups=defaultdict(list)
            for s,d,_ in rows:groups[s].append(d)
            boot=sum(rng.choice(g,(4000,len(g)),replace=True).sum(axis=1) for g in groups.values())
            out[stage]=dict(gains=w,losses=l,net=w-l,different=sum(c for _,_,c in rows),exact_sign_p=exact(w,l),
                            stratified_bootstrap_net_95=np.quantile(boot,[.025,.975]).tolist())
        physical[left+"|"+right]=out
    pred={};examples={}
    for control in ("independent","procedural"):
        c=Counter();errors=defaultdict(list);by_map={}
        for p in sorted((HERE/"validation").glob("*.json")):
            rec=read(p);dc=Counter();sl=defaultdict(lambda:[0.,0])
            for z in rec["states"]:
                A=z["models"]["joint"];B=z["models"][control];as_,bs=A["stats"],B["stats"]
                dc["states"]+=1;dc["only_joint_coverage"]+=as_[6]>0 and bs[6]==0;dc["only_control_coverage"]+=as_[6]==0 and bs[6]>0
                dc["both_covered"]+=as_[6]>0 and bs[6]>0
                oracle=np.array(z["true_fastest"]);shortest=int(oracle.min());a=A["recommended"];b=B["recommended"]
                if shortest<16000:
                    dc["winnable"]+=1;dc["different"]+=a!=b
                    dc["opt_gain"]+=oracle[a]==shortest and oracle[b]!=shortest;dc["opt_loss"]+=oracle[a]!=shortest and oracle[b]==shortest
                    dc["faster"]+=oracle[a]<oracle[b];dc["slower"]+=oracle[a]>oracle[b]
                    dc["viability_gain"]+=oracle[a]<16000 and oracle[b]>=16000;dc["viability_loss"]+=oracle[a]>=16000 and oracle[b]<16000
                    labels=[]
                    if oracle[a]==shortest and oracle[b]!=shortest:labels.append("joint-optimal")
                    if oracle[a]!=shortest and oracle[b]==shortest:labels.append("control-optimal")
                    if as_[6] and not bs[6]:labels.append("only-joint-match")
                    if not as_[6] and bs[6]:labels.append("only-control-match")
                    for label in labels:
                        key=control+"/"+label
                        if key not in examples:
                            examples[key]=dict(name=rec["name"],geometry=rec["geometry"],tier=rec["tier"],step=z["step"],
                                  view=z["view"],previous=z["previous"],true_fastest=z["true_fastest"],w9=z["w9"],
                                  joint_action=a,control_action=b,joint_matches=as_[6],control_matches=bs[6],
                                  joint_grid=A["samples"][2],control_grid=B["samples"][2])
                for q,label in enumerate(("proposed","conditioned")):
                    left,right=A["spatial"][q],B["spatial"][q]
                    if not left or not right:continue
                    for key in ("door","turn","straight-ew","straight-ns","square"):
                        if key not in left or key not in right:continue
                        assert left[key][1]==right[key][1];item=sl[label+"/"+key]
                        item[0]+=left[key][0]-right[key][0];item[1]+=left[key][1]
            by_map[rec["geometry"]]={k:int(v) for k,v in dc.items()};c.update(dc)
            for k,v in sl.items():errors[k].append(v)
        intervals={}
        for key,vals in errors.items():
            arr=np.array(vals);sample=rng.integers(len(vals),size=(4000,len(vals)))
            boot=arr[:,0][sample].sum(axis=1)/np.maximum(1,arr[:,1][sample].sum(axis=1))
            intervals[key]=dict(joint_minus_control_brier=float(arr[:,0].sum()/arr[:,1].sum()),
                geometry_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),maps=len(vals),cell_or_motif_targets=int(arr[:,1].sum()))
        pred[control]=dict(counts={k:int(v) for k,v in c.items()},brier=intervals,map_effects=by_map)
    write(HERE/"comparisons.json",dict(physical=physical,held_geometry=pred,bootstrap_seed=782391))
    write(HERE/"geometry-cases.json",examples)
if __name__=="__main__":main()
