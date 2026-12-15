"""Rank supplementary TRAIN starts by frozen wave9 sensitivity without inspecting any returns."""
from collections import defaultdict
from dataclasses import replace
import json
from banks import HERE,rows,write
from core import env_for,legal,q9,np

def main():
    initial=json.loads((HERE/"training-order.json").read_bytes())["ids"]
    data={r["name"]:r for r in rows("fit")}
    start=112;inspected=initial[start:start+420];measure={}
    for index,name in enumerate(inspected):
        r=data[name];v=env_for(r).view;mask=legal(v)
        if len(mask)<2:
            measure[name]=dict(changes=0,span=-1.,native_gap=99.,tier=r["tier"]);continue
        native=np.asarray(q9(v,(None,None)));own=int(native.argmax())
        native_gap=sorted((float(native[a]) for a in mask),reverse=True)
        gap=(native_gap[0]-native_gap[1])/max(.25,float(native[mask].std()))
        variants=[]
        for df,dh in ((-4,0),(4,0),(0,-2),(0,2)):
            if not (0<v.fuel+df<=100 and 0<v.health+dh<=100):continue
            changed=replace(v,fuel=v.fuel+df,health=v.health+dh)
            z=np.asarray(q9(changed,(None,None)))
            best=max((float(z[a]-z[own]) for a in mask if a!=own))/max(.25,float(z[mask].std()))
            variants.append([df,dh,int(z.argmax()),best])
        measure[name]=dict(changes=sum(k[2]!=own for k in variants),span=max(k[3] for k in variants)+gap,
                           native_gap=gap,tier=r["tier"],own=own,perturbed_scores=variants)
    # Maintain tier diversity, then interleave a third from the original registered mixed stream.
    strata=defaultdict(list)
    for i,name in enumerate(inspected):
        z=measure[name]
        strata[z["tier"]].append(((-int(z["changes"]>0),-z["changes"],-z["span"],z["native_gap"],i),name))
    for group in strata.values():group.sort(reverse=True)
    ranked=[]
    while any(strata.values()):
        for tier in ("H1","H2","H3","H4"):
            if strata[tier]:ranked.append(strata[tier].pop()[1])
    priority=iter(ranked);broad=iter(initial[start:]);out=initial[:start];seen=set(out)
    for i in range(96):
        stream=broad if i%3==2 else priority
        name=next(x for x in stream if x not in seen)
        out.append(name);seen.add(name)
    out.extend(x for x in initial if x not in seen)
    assert len(out)==len(set(out))==len(initial)
    write(HERE/"final-order.json",dict(ids=out,fit_only=True,random_end=48,mixed_end=start,
        screened_end=start+96,measurements=measure,screened_maps=inspected,
        counts=dict(changes=sum(z["changes"]>0 for z in measure.values()),screened=len(inspected))))
    print("screen",len(measure),sum(z["changes"]>0 for z in measure.values()),flush=True)
if __name__=="__main__":main()
