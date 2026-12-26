"""Rebuild nearest actual fragments independently and identify each input's contribution."""
from collections import Counter,defaultdict
from itertools import islice
import json
import numpy as np
from common import HERE,SOURCE,restore,read,write
from measure import bundles,metric
from analogs import encode,MODES
from check_retrieval import orientations,D
NAMES="walls geo pattern df dr parity fl fh rl rh bx by fx fy rx ry".split()
DTYPE=np.dtype(list(zip(NAMES,["<u8","<u2",*(["u1"]*8),*(["i1"]*6)])))
POPC=np.array([x.bit_count() for x in range(256)],dtype=np.int16)
def trace(data,bucket,e,z,training):
    patch,args=encode(restore(e["view"]),e["old"]);hits=[];n=len(training)
    best=np.full(n,20000,dtype=np.int32)
    for t,(v,q,mapping) in enumerate(orientations(patch,args)):
        pat=sum((v[(dy+3)*7+dx+3]==35)<<a for a,(dx,dy) in enumerate(D));df,dr=q[2:4]
        i,j=np.searchsorted(bucket,[64*pat+max(0,df-2),64*pat+df+3]);k=np.arange(i,j);r=data[k];g=r["geo"]
        if not len(g):continue
        prev=D.index(tuple(q[:2]));bit=1<<prev
        masks=[sum(int(predicate(c))<<idx for idx,c in enumerate(v)) for predicate in (lambda c:c!=63,lambda c:c==35)]
        differ=(r["walls"]^np.uint64(masks[1]))&np.uint64(masks[0])
        wall=POPC[differ.view(np.uint8).reshape(-1,8)].sum(1).astype(np.int32)*3
        def arr(s):return r[s].astype(np.int32)
        def diff(s,k):return np.abs(arr(s)-q[k])
        def slope(lo,hi):return ((r[hi]&bit)!=0).astype(np.int32)-((r[lo]&bit)!=0).astype(np.int32)
        time=7*((slope("fl","fh")!=q[4]).astype(int)+(slope("rl","rh")!=q[5]).astype(int))
        distance=5*diff("df",2)+np.minimum(12,diff("dr",3))
        par=(r["parity"]%2!=q[6]%2).astype(int)+(r["parity"]//2!=q[7]%2).astype(int)
        offsets=np.minimum(6,np.maximum(diff("bx",10),diff("by",11))//3)
        for s,ix in (("f",12),("r",14)):
            if q[ix]!=100:offsets+=np.minimum(8,np.maximum(diff(s+"x",ix),diff(s+"y",ix+1)))
        parts=np.column_stack((wall,distance,time,par,offsets));cost=parts.sum(1)
        np.minimum.at(best,g,cost)
        votes=np.column_stack([(r["fl"]&(1<<a))!=0 for a in mapping])
        hits.append((t,k,g,cost,parts,votes))
    avail=np.sort(best[best<20000]);assert len(avail);cut=avail[min(47,len(avail)-1)];low=avail[0]
    tallies=np.zeros((n,8));counts=np.zeros(n,int);examples={}
    for t,k,g,cost,parts,votes in hits:
        ok=(cost==best[g])&(cost<=cut);np.add.at(counts,g[ok],1);np.add.at(tallies,g[ok],votes[ok])
        for u in np.flatnonzero(ok):
            geo=int(g[u])
            if geo in examples:continue
            rec=data[k[u]];row=training[geo];idx=next((x,y) for y,l in enumerate(row["grid"]) for x,c in enumerate(l) if c=="B")
            x,y=idx[0]-int(rec["bx"]),idx[1]-int(rec["by"]);grid=row["grid"]
            square=["".join(grid[j][i] if 0<=j<len(grid) and 0<=i<len(grid[0]) else "#" for i in range(x-3,x+4)) for j in range(y-3,y+4)]
            examples[geo]=dict(row_number=6000+geo,geometry=row["geometry"],center=[x,y],training_square=square,orientation=t,
                vote=votes[u].astype(int).tolist(),cost_parts=parts[u].astype(int).tolist(),cost=int(cost[u]))
    valid=counts>0;weights=np.exp(-(best[valid]-low)/6);p=(1+(weights[:,None]*tallies[valid]/counts[valid,None]).sum(0))/(2+sum(weights))
    assert np.max(np.abs(p-np.array(z["methods"]["full"]["local"])))<1e-12
    assert valid.sum()==z["methods"]["full"]["stats"][2]
    return dict(patch=[patch[i:i+7].decode() for i in range(0,49,7)],args=args.tolist(),weighted_probabilities=p.tolist(),matched=int(valid.sum()),
                best=int(low),cut=int(cut),examples=[dict(examples[g],equal_nearest_on_geometry=int(counts[g])) for g in sorted(examples,key=lambda g:(best[g],g))[:4]])
def main():
    stages=[f"bank-{i}" for i in range(106,110)];bs=bundles(stages);v=read(HERE/"validation.json");threshold=v["threshold"]
    primary=v["methods"]["full"];events=sorted(primary["changed"],key=lambda z:z["geo"])
    chosen=[]
    for y in (1,-1,0):chosen.extend([e for e in events if e["gain"]==y][:3])
    dtype=DTYPE;data=np.fromfile(HERE/"index.bin",dtype,offset=16);buckets=64*data["pattern"].astype(np.int32)+data["df"]
    with SOURCE.open(encoding="utf8") as stream:training=list(map(json.loads,islice(stream,6000,10000)))
    bygeo={g:(n,es) for g,n,es in bs};traces=[]
    for ch in chosen:
        n,es=bygeo[ch["geo"]];e,z=next((e,z) for e,z in es if e["step"]==ch["step"])
        traces.append(dict(event=ch,evidence=trace(data,buckets,e,z,training)))
    # Descriptive matched score ablations retain the very same threshold and support.
    for _,_,es in bs:
        for e,z in es:
            for key,p in (("grammar_matched",z["grammar"]),("local_only",z["methods"]["full"]["local"]),("turn_matched",z["turn"])):
                z["methods"][key]=dict(z["methods"]["full"],p=p)
    methods={m:metric(bs,m,threshold) for m in ("grammar_matched","local_only","turn_matched")}
    paired={};by_map={}
    for m in (*MODES,"grammar_matched","local_only","turn_matched"):
        delta=defaultdict(dict)
        for geom,name,es in bs:
            vals=[]
            for e,z in es:
                f=z["methods"]["full"];h=z["methods"][m]
                if min(f["stats"][2],h["stats"][2])<12 or not any(z["possible"]):continue
                p=np.array(f["p"]);pp=np.array(h["p"]);act=e["legal"];y=np.isin(act,e["decreasing"])
                vals.append(float(np.mean((pp[act]-y)**2-(p[act]-y)**2)))
            if vals:delta[geom]=float(np.mean(vals))
        vals=np.array(list(delta.values()));rng=np.random.default_rng(893351106)
        ci=np.quantile(rng.choice(vals,(4000,len(vals)),replace=True).mean(1),[.025,.975]).tolist() if len(vals) else []
        paired[m]=dict(maps=len(vals),mean_brier_improvement=float(np.mean(vals)) if len(vals) else None,bootstrap95=ci)
    from metrics_io import save
    save(HERE/"local-explanations.json",dict(cost_parts=["visible_walls","gauges","previous","parity","offsets"],fragments=traces,paired_brier=paired,matched_ablation=methods))
    print("full-index fragment replay",len(traces),paired,flush=True)
if __name__=="__main__":main()
