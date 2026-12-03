"""Score only the proposed layouts, with the exact same weights and implementation as a real robot."""
import numpy as np
from fit_density_worlds import load
from prepare_wave3 import HERE,SURVEY,put,encode,digest
from layout_weights import proposed_scores


def main():
    _,held,counts=load()
    tags=("uniform","shape","shape_dfs")
    stats={tag:dict(states=0,legal=0,sse=0.,changed=0,better=0,worse=0,
                    changed_top_vs_uniform=0,changed_action_vs_uniform=0) for tag in tags}
    for i,t,x,p,mask,own,legal in held:
        if len(x)<2:continue
        scores=proposed_scores(x[1:],p[1:],mask[1:])
        truth=mask[0,t%2].astype(bool)
        for j,(tag,est) in enumerate(zip(tags,scores)):
            best=int(np.where(legal,est,-1).argmax())
            selected=best if len(x)>=3 and est[best]-est[own]>=.20 else int(own)
            if j==0:uniform_top,uniform_action=best,selected
            d=stats[tag]
            d["states"]+=1;d["legal"]+=int(legal.sum())
            d["sse"]+=float(((truth[legal]-est[legal])**2).sum())
            d["better"]+=int(truth[selected] and not truth[own]);d["worse"]+=int(truth[own] and not truth[selected])
            d["changed"]+=int(selected!=own);d["changed_top_vs_uniform"]+=int(best!=uniform_top)
            d["changed_action_vs_uniform"]+=int(selected!=uniform_action)
    for d in stats.values():d["brier"]=d["sse"]/d["legal"]
    put(SURVEY/"density-ratios-held-public.json",encode(dict(geometries=counts,metrics=stats,
        prior=digest(SURVEY/"density-ratios-fit.json"),weights=digest(SURVEY/"density-ratios.npz"),
        shared_implementation=digest(SURVEY/"layout_weights.py"),
        method="The actual train-only layout is removed before all logits, ratio clipping, normalization and physical action votes. Its mask is used only to score the resulting estimates.")))
    print(stats,flush=True)

if __name__=="__main__":main()
