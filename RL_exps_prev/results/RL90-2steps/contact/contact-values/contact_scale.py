"""Compute-matched label-volume ablation on the separate 240 training-validation geometries."""
import json
import sys
import numpy as np
import torch
import fit_contact as fit
from contact_banks import HERE,put,sha
SEED=417071
def metrics(file,val):
    p=torch.load(file,map_location="cpu",weights_only=True);net=fit.pol.ContactNet(p["width"])
    net.load_state_dict(p["state"]);net.eval();out=[]
    with torch.inference_mode():
        for j in range(0,len(val["m"]),128):
            x,m,*_=fit.to_tensors(val,slice(j,j+128),"cpu");o=net(x,m)
            out.append(torch.cat([o[:,:,:6].softmax(-1),o[:,:,10,None],o[:,:,14,None].sigmoid()],2).numpy())
    out=np.concatenate(out);mask=val["m"];rows=out[mask];truth=val["y"][mask]
    counts=[0,0]
    for j in range(len(mask)):
        for a in np.flatnonzero(mask[j]):
            for b in np.flatnonzero(mask[j]):
                t=val["y"][j];ta,tb=np.expm1(2*t[a,2]),np.expm1(2*t[b,2])
                if a>=b or t[a,1]<0 or t[a,1]!=t[b,1] or abs(ta-tb)<1.9:continue
                counts[0]+=int((out[j,a,6]<out[j,b,6])==(ta<tb));counts[1]+=1
    return dict(n=len(rows),first_kind_accuracy=float((rows[:,:6].argmax(1)==truth[:,0]).mean()),
      time_mae=float(abs(np.expm1(2*rows[:,6].clip(0,3))-np.expm1(2*truth[:,2])).mean()),
      viability_brier=float(((rows[:,7]-truth[:,6])**2).mean()),ordered_time_pairs=counts,sha256=sha(file))
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    val=fit.extract("validation")
    if sys.argv[1]=="archived":
        old=fit.extract("archived");tmp=HERE/"archive-only";tmp.mkdir(exist_ok=True)
        put(HERE/"label-volume-design.json",dict(seed=SEED,updates=fit.STEPS,same_validation_maps=240,comparison="Single same-seed contact model with only 600 archived geometries versus 600 archived + 2400 newly rolled geometries. Diagnostic forecasts; no transfer-based selection."))
        xx=old["x"][old["m"]].astype(np.float32);stats=(xx.mean(0),xx.std(0).clip(.04));del xx
        oldroot=fit.HERE;fit.HERE=tmp
        receipt=fit.train("contact",SEED,old,val,stats,fit.sampling(old))
        fit.HERE=oldroot
        target=HERE/"archive-only.pt";src=tmp/receipt["filename"]
        if not target.exists():target.write_bytes(src.read_bytes())
        assert sha(target)==receipt["sha256"]
        put(HERE/"archive-only-fit.json",dict(fit=receipt,validation=metrics(target,val)))
    else:
        put(HERE/"matched-scale-comparison.json",dict(archive=metrics(HERE/"archive-only.pt",val),
             enlarged=metrics(HERE/f"contact-{SEED}.pt",val),registration=sha(HERE/"label-volume-design.json")))
if __name__=="__main__":main()
