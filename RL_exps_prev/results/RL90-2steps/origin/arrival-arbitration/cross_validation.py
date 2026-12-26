"""Score fitted arbitration rules out of geometry on the recorded one-step terminal comparisons."""
import json
import numpy as np
from banks import HERE,rows,write
from controller import HOW,values,action
from fit import samples,fit_model,system
import origin

def main():
    training=json.loads((HERE/"model.json.training.json").read_bytes())
    paths=[HERE/"fit"/name for name in training["files"]]
    names=json.loads((HERE/"feature-schema.json").read_bytes())
    obs=[json.loads(p.read_bytes()) for p in paths]
    x,y,secondary,w,geos,groups,_=samples(paths)
    geom=np.array(geos);fold=np.array([int(g[:8],16)%5 for g in geom])
    ox,oy,og=origin.training_data(obs,{r["name"]:r for r in rows("fit")})
    ofold=np.array([int(g[:8],16)%5 for g in og])
    returns=[None]*len(y)
    for held in range(5):
        use=fold!=held
        model=fit_model(x[use],y[use],secondary[use],w[use],groups[use],names,geom[use])
        inferred=origin.train(ox[ofold!=held],oy[ofold!=held],og[ofold!=held])
        extra=np.array([origin.additions(v,names,inferred) for v in x[use]])
        mu=extra.mean(0);sd=np.maximum(.2,extra.std(0))
        scaled=np.clip((x[use]-model["center"])/model["scale"],-3,3)[:,model["keep"]]
        z=np.column_stack((np.ones(int(use.sum())),scaled,np.clip((extra-mu)/sd,-3,3)))
        coef=system(z,y[use]+.10*(y[use]==0)*secondary[use],w[use]*np.where(y[use]==0,1.,3.),16.0)
        model.update(origin=inferred,origin_mu=mu.tolist(),origin_sd=sd.tolist(),origin_coef=coef.tolist())
        for i in np.flatnonzero(~use):returns[i]=values(model,x[i],groups[i].tolist())
    index=0;result={m:dict(overrides=0,wins=0,losses=0,changed_geometries=set(),correct_contrast=0) for m in HOW}
    for r in obs:
        for e in r["examples"]:
            qs={}
            for k in e["alternatives"]:
                qs[int(k)]=returns[index];index+=1
            b=e["votes"][0]
            ok={int(k):int(t["outcome"]=="SUCCESS") for k,t in e["branches"].items()}
            contrast=len(set(ok.values()))>1
            for mode,z in result.items():
                a=action(mode,b,qs)
                z["overrides"]+=a!=b;z["wins"]+=ok[a]>ok[b];z["losses"]+=ok[a]<ok[b]
                z["correct_contrast"]+=bool(contrast and ok[a]==max(ok.values()))
                if a!=b:z["changed_geometries"].add(r["geometry"])
    for z in result.values():z["changed_geometries"]=len(z["changed_geometries"])
    assert index==len(y)
    write(HERE/"cross-validation.json",dict(fold_rule="first eight geometry SHA digits as integer modulo 5",
          examples=training["natural_examples"],contrasts=sum(training["contrasts"].values()),modes=result,
          scope="One recorded proposed first action, then common wave9. Each fit excludes its scored geometries; no rule was selected here."))

if __name__=="__main__":main()
