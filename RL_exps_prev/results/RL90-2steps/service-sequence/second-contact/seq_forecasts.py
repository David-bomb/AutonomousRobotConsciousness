"""On held-out training geometries, compare scores, endpoint forecasts, and fully observed sibling choices."""
from collections import Counter
from itertools import combinations
import json
import numpy as np
import torch
import seq_policy as P
from seq_fit import dataset,KINDS
from seq_banks import HERE,rows,put,sha
def forecasts():
    torch.set_num_threads(1);d=dataset("val");sm=d["m"];y=d["y"];phase=d["phase"];fr=json.loads((HERE/"freeze.json").read_bytes())
    scores={};configs={}
    for name in ("long","short"):
        c=P.load((HERE/fr["arms"][name]["file"]).read_bytes());configs[name]=c.cfg;pred=[]
        with torch.inference_mode():
            for i in range(0,len(sm),128):
                xx=torch.from_numpy(d["x"][i:i+128].astype(np.float32));mm=torch.from_numpy(sm[i:i+128]);parts=[]
                for net in c.models:
                    o=net(xx,mm)
                    z=torch.cat([o[:,:,:6].softmax(-1),o[:,:,6:8],o[:,:,8:12].sigmoid(),o[:,:,12:14],o[:,:,14:20].softmax(-1),o[:,:,20:]],2)
                    parts.append(z.numpy())
                pred.append(np.stack(parts,1))
        scores[name]=np.concatenate(pred)
    def summary(pred,t):
        if not len(t):return {}
        actual=t[:,0].astype(int);diff=actual!=pred[:,:6].argmax(1);hit=actual<2;surv=t[:,3];p=pred[:,8]
        bins=[]
        for i in range(5):
            m=(p>=i/5)&(p<((i+1)/5 if i<4 else 1.01))
            if m.any():bins.append([int(m.sum()),float(p[m].mean()),float(surv[m].mean())])
        mat=np.zeros((6,6),int);np.add.at(mat,(actual,pred[:,:6].argmax(1)),1)
        durations=np.expm1(3*np.maximum(0,pred[:,6]).clip(0,3));truth=np.expm1(3*t[:,1])
        return dict(n=len(t),event_accuracy=float(1-diff.mean()),reach_brier=float(((p-surv)**2).mean()),
                    time_mae=float(abs(durations-truth).mean()),opposite_or_first_resource_mae_ticks=float(abs(45*(t[hit,2]-pred[hit,7])).mean()) if hit.any() else None,
                    confusion=mat.tolist(),reach_calibration=bins)
    metrics={};curves={};decisions={};selected={k:[] for k in ("W9","contact","long","short","short-fixed")}
    source={c["geometry"]:s for s in ("archive-val","fresh-val") for c in rows(s)}
    for name,ss in scores.items():
        u=ss.mean(1)
        for j,scope in enumerate(("short","long")):
            labels=y[:,:,j]
            for i,group in ((-1,"all"),(0,"pre"),(1,"post-F"),(2,"post-R")):
                m=sm&(labels[:,:,0]>=0)
                if i>=0:m&=phase[:,None]==i
                if m.any():metrics[name+" vs "+scope+"/"+group]=summary(u[m],labels[m])
            for typ in ("archive-val","fresh-val"):
                m=sm&(labels[:,:,0]>=0)&np.array([source[n]==typ for n in d["names"]])[:,None]
                metrics[name+" vs "+scope+"/"+typ]=summary(u[m],labels[m])
    for n,mask in enumerate(sm):
        x=d["x"][n];pr=x[:,-1].astype(bool)&mask;public_phase=int(np.argmax(x[0,313:317]));q=d["q"][n].astype(np.float32)
        old=d["base"][n]
        if int(q.argmax())!=old:q[old]=np.nextafter(q.max(),np.float32(np.inf))
        ac={"W9":d["w9"][n],"contact":old}
        for label,h,cfg in (("long","long",configs["long"]),("short","short",configs["short"]),("short-fixed","short",configs["long"])):
            ac[label]=old if public_phase==3 else P.choose_scores((scores[h][n],mask,pr,q,public_phase),cfg).argmax()
        for label,a in ac.items():
            selected[label].append(int(a));phase_name=("pre","post-F","post-R")[phase[n]];key=label+"/"+phase_name
            stats=decisions.setdefault(key,Counter());z=y[n,a,1];b=y[n,old,1]
            stats["forks"]+=1;stats["different_to_contact"]+=int(a!=old);stats["true_long_reached"]+=int(z[3])
            stats["gains_to_contact"]+=int(z[3]>b[3]);stats["losses_to_contact"]+=int(z[3]<b[3]);stats["utility_sum_delta"]+=float(z[7]-b[7])
        for a,b in combinations(np.flatnonzero(mask),2):
            ta,tb=y[n,a,1],y[n,b,1]
            if ta[3]==tb[3]:continue
            for name in ("short","long"):
                z=scores[name][n].mean(0);stat=curves.setdefault(name+"/"+("pre","post-F","post-R")[phase[n]],Counter())
                stat["opposite_reach_pairs"]+=1;stat["ranked_survivor_correct"]+=int((z[a,8]>z[b,8])==(ta[3]>tb[3]))
    raw=HERE/"validation-actions.npz"
    if not raw.exists():np.savez_compressed(raw,names=d["names"],step=d["times"],truth=y,legal=sm,phase=phase,short=scores["short"].astype(np.float16),
        long=scores["long"].astype(np.float16),**{"chosen_"+k:np.asarray(v,np.uint8) for k,v in selected.items()})
    put(HERE/"validation-forecasts.json",dict(metrics=metrics,matched_real_action_decisions=decisions,opposite_survival_order=curves,
        kind_order=KINDS,archive_sha256=sha(raw),scope="Same frozen weights, recorded training-side public tensors FP16, closed-loop transfer uses native full-precision features. Short labels are censored after the first achieved service."))
if __name__=="__main__":forecasts()
