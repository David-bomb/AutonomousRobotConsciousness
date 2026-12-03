from collections import Counter
from common import *
from torch.nn import functional as F


def panels():
    spl=split();n=json.loads((RUN/"W01p/budget.json").read_text())["per_family"]
    groups={"fit":[i for fam in spl["fit"] for i in fam[:n]],"tune":sum(spl["tune"],[]),"held":sum(spl["held"],[])}
    by_id={i:role for role,ix in groups.items() for i in ix}
    if len(by_id)!=sum(map(len,groups.values())):raise ValueError("overlap")
    result={role:[] for role in groups};seen=set()
    for tag in ("W01p","W01t"):
        ids=[s["i"] for s in read(RUN/tag/"maps.jsonl")]
        if seen.intersection(ids) or len(set(ids))!=len(ids):raise ValueError("repeated map")
        seen.update(ids)
        for obs in read(RUN/tag/"observations.jsonl"):
            result[by_id[obs["i"]]].append(obs)
    if seen!=set(by_id):raise ValueError("incomplete panel")
    return result


def arrays(rows,device,variant="x"):
    return [torch.as_tensor(np.asarray(v),device=device,dtype=torch.float32) for v in
            ([r[variant] for r in rows],[r["base"] for r in rows],[r["good"] for r in rows],
             [r["family"]=="baffles" for r in rows])]


@torch.no_grad()
def measure(m,rows,out,tag):
    maps={};device=next(m.adjust.parameters()).device
    for r in rows:
        counts=maps.setdefault(r["i"],Counter(family_baffle=int(r["family"]=="baffles")))
        counts["samples"]+=1
        if not r["available"]:continue
        good=np.array(r["good"])
        baseline=int(np.argmax(r["base"]))
        counts["eligible"]+=1;counts["baseline_correct"]+=int(good[baseline])
        for name in ("x","equal"):
            x,s,_,_=arrays([r],device,name)
            a=int(m(x,s)[0].argmax());counts[name+"_correct"]+=int(good[a])
            counts[name+"_changes"]+=int(a!=baseline)
            counts[name+"_wrong_changes"]+=int(a!=baseline and not good[a])
        counts["exact_worlds"]+=round(r["x"][0][5]*12)
    for i,c in maps.items():append(out/(tag+"-maps.jsonl"),dict(index=i,**c))
    summary={}
    for group in (0,1):
        subset=[c for c in maps.values() if c["family_baffle"]==group]
        agg=sum(subset,Counter());agg["maps"]=len(subset)
        agg["eligible_maps"]=sum(c["eligible"]>0 for c in subset)
        agg["changed_maps"]=sum(c["x_changes"]>0 for c in subset)
        agg["wrong_changed_maps"]=sum(c["x_wrong_changes"]>0 for c in subset)
        summary["baffles" if group else "other"]=dict(agg)
    write(out/(tag+".json"),summary)


def main():
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("W02p","W02t"))
    tag=p.parse_args().tag;out=output(tag);torch.set_num_threads(1)
    sets=panels();fit=[r for r in sets["fit"] if r["available"]]
    if not fit:raise ValueError("zero compatible observations in fit")
    m=initial();m.adjust.cuda();m.recognize.cuda()
    params=[*m.adjust.parameters(),*m.recognize.parameters()]
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.001);rng=np.random.default_rng(67003)
    x,s,y,fam=arrays(fit,"cuda")
    start=1
    if tag=="W02t":
        state=torch.load(RUN/"W02p/resume.pt",map_location="cpu",weights_only=True)
        m.load_state_dict(state["model"]);opt.load_state_dict(state["opt"])
        rng.bit_generator.state=state["rng"];start=2
    for u in range(start,2 if tag=="W02p" else 1201):
        idx=rng.choice(len(fit),64,replace=True)
        obs,base,truth,family=[v[idx] for v in (x,s,y,fam)]
        logits,membership=m(obs,base)
        target=truth/truth.sum(-1,keepdim=True)
        loss=-(target*F.log_softmax(logits,-1)).sum(-1).mean()+.2*F.binary_cross_entropy_with_logits(membership,family)
        if tag=="W02p":
            old=[v.detach().clone() for v in params];before=logits.detach().softmax(-1)
        opt.zero_grad();loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(params,1.));opt.step()
        if u==1 or u%100==0:append(out/"updates.jsonl",dict(u=u,loss=float(loss.detach()),grad=grad))
        if tag=="W02p":
            with torch.no_grad():
                probabilities=m(obs,base)[0].softmax(-1)
                dp=float((probabilities-before).abs().max())
                dw=max(float((v-q).abs().max()) for v,q in zip(params,old))
            write(out/"result.json",dict(weights=dw,physical_probability=dp,gpu=torch.cuda.get_device_name(),
                                        device=str(next(m.adjust.parameters()).device),peak=torch.cuda.max_memory_reserved()))
            if min(dw,dp)<=0:raise ValueError("no physical change on first packet")
    if tag=="W02p":
        torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
    else:
        torch.save(m.state_dict(),out/"frozen.pt")
        for role in ("tune","held"):measure(m,sets[role],out,role)
        write(out/"result.json",dict(sha=sha(out/"frozen.pt"),fit_samples=len(fit)))


if __name__=="__main__":main()
