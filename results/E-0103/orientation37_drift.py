"""Измерить, какие действия изменились на исходных учебных картах после переноса 37."""
from collections import Counter
from pathlib import Path
from statistics import median
import torch
from frontier_data import FOLDER
from orientation37_sources import OUT as BANK
from orientation37_transfer import OUT as STUDY,PARENT,CONTROL,SLOW
from policy_impl import batch,encode
from protocol import HERE,SEED,course,digest,read
from retry_candidates import rides
from train_policy_drift import network

OUT=HERE/"orientation37-drift"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    roots={label:HERE/"runs"/f"grpo-g4-{origin}-s{SEED}-elite-transfer/131072" for label,origin in (("standard",CONTROL),("quarter",SLOW))}
    reg=dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),reference=digest(BANK/"result.json"),closed=digest(STUDY/"complete.json"),
             source=digest(PARENT/"weights.pt"),models={k:digest(f/"weights.pt") for k,f in roots.items()},
             design="Re-drive both final 131072-budget greedy actors on all original 960 train geometries. Compare gains/losses "
             "to the native preparatory37. On the first shared public observation where actions diverge, compare true eight-way "
             "categorical KL(current||source) and probability of the source move at T=.25; include both gains and losses. "
             "A fixed-source KL comparison is eligible if ordinary-rate training loses >=20 prior training finishes and its median "
             "KL at their first divergent actions is >=.10 nat. This is diagnostic association, not proof KL caused the failures.")
    course.register(OUT/"registration.json",reg)
    source=network(PARENT/"weights.pt")
    folder=read(BANK/"result.json")
    tasks=read(FOLDER/"train.json")["native"]
    outcomes={}
    for label,root in roots.items():
        net=network(root/"weights.pt")
        counts=Counter()
        details=[]
        files={}
        for i in range(0,len(tasks),20):
            if (HERE/"verified-target.json").exists(): return
            group=tasks[i:i+20]
            name=f"{i:04d}.json"
            original=BANK/"train"/name
            assert digest(original)==folder["for37"]["train"][name]
            dest=OUT/label/name
            if not dest.exists(): course.register(dest,rides(net,group,0.,SEED))
            files[name]=digest(dest)
            for row,a,b in zip(group,read(original),read(dest),strict=True):
                assert a["name"]==b["name"]==row["name"]
                x,y=a["success"],b["success"]
                counts.update(n=1,before=x,after=y,lost=x and not y,gained=y and not x,shared=x and y)
                if x==y: continue
                j=next(z for z,(u,v) in enumerate(zip(a["commands"],b["commands"])) if u!=v)
                env=course.CourseRide(row)
                for cmd in a["commands"][:j]: assert not env.step(int(cmd))[1]
                inputs=batch([encode(env.view())],"cpu")
                ref=(source(*inputs)/.25).double().log_softmax(1)[0]
                cur=(net(*inputs)/.25).double().log_softmax(1)[0]
                u,v=int(a["commands"][j]),int(b["commands"][j])
                assert int(ref.argmax())==u and int(cur.argmax())==v
                details.append(dict(parent=row["task_id"],kind="lost" if x else "gained",prefix=j,ref_action=u,new_action=v,
                                    prior=float(ref[u].exp()),current=float(cur[u].exp()),reverse_kl=float((cur.exp()*(cur-ref)).sum())))
        by={}
        for tag in ("lost","gained"):
            subset=[e for e in details if e["kind"]==tag]
            assert len(subset)==counts[tag]
            by[tag]={k:median(r[k] for r in subset) if subset else None for k in ("prefix","prior","current","reverse_kl")}
        outcomes[label]=dict(counts=counts,medians=by,cases=details,files=files)
        print("Native37 drift",label,dict(counts),by,flush=True)
    a=outcomes["standard"]
    gate=a["counts"]["lost"]>=20 and a["medians"]["lost"]["reverse_kl"]>=.1
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes,anchor_eligible=gate))


if __name__=="__main__": main()
