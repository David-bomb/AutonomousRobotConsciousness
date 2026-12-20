"""Умеет ли политика предпочесть полезную альтернативу в точке повтора на train?"""
from pathlib import Path
import statistics
import torch

from protocol import HERE, course, digest, read
from service_cyclelesson48 import OUT as TRIAL, FOLDER, SOURCE, prepare
from service_postcredit48_v2 import data_of, BANK
from service_post48 import mask
from service_radial47 import state, policy
from service_firstchange179 import TEMPS, expected

OUT = HERE/"service-followup"/"logits-179.json"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    report = read(TRIAL/"complete.json")
    reg = read(TRIAL/"registration.json")
    assert report["registration"]==digest(TRIAL/"registration.json")
    assert reg["weights"]==digest(SOURCE/"weights.pt")
    _,within,_,_ = prepare()
    z,(a,b,r),_ = data_of(0)
    known = torch.from_numpy(mask({k:z[k].numpy() for k in ("q","action","step")}))
    old = state(SOURCE)
    original = policy(SOURCE/"weights.pt","cpu")
    baseline = original.head(z["head"])
    assert torch.allclose(baseline,z["q"],atol=2.e-5) and torch.equal(baseline.argmax(1),a)
    sites = []
    masses = {str(t):[] for t in TEMPS}
    for item in within:
        i = item["index"]
        pos = torch.where(z["index"]==i)[0]
        q = z["q"][pos]
        k = known[pos]
        difference = q.max(1,keepdim=True).values-q
        good = k & (r[pos]>0) & (difference<=.1)
        good[:item["onset"]] = False
        hit = int(torch.where(good.any(1))[0][0])
        alt = int(difference[hit].masked_fill(~good[hit],torch.inf).argmin())
        index = int(pos[hit])
        assert z["step"][index]==hit and item["onset"]<=hit<item["first_repeat"]
        sites.append(dict(task=item["task_id"],row=i,step=hit,index=index,action=int(a[index]),alt=alt,
                          gap=float(difference[hit,alt]),period=item["period"],
                          service_visible=bool(z["head"][index,552:615].reshape(9,7)[:,5:].any())))
        for t in TEMPS:
            values = expected(q,a[pos],k,good,good,hit,t)
            masses[str(t)].append({name:values[name] for name in ("reach","close")})
    first = torch.tensor([s["index"] for s in sites])
    alt = torch.tensor([s["alt"] for s in sites])
    rows = torch.arange(len(sites))
    oldgap = baseline[first,a[first]]-baseline[first,alt]
    assert len(sites)==11 and all(abs(x-float(z["gap"]))<2.e-5 for x,z in zip(oldgap,sites,strict=True))
    results = {}
    for p in report["outcomes"]+report["repeat"]:
        if p["planned_groups"]!=66:
            continue
        path = HERE/"runs"/f'{p["method"]}-g4-{p["origin"]}-s{p["seed"]}-{TRIAL.name}'/str(p["commands"])
        assert p["weights"] == digest(path/"weights.pt")
        now = state(path)
        key = "head.0.weight"
        assert set(now)==set(old)
        assert all(torch.equal(value,now[k]) for k,value in old.items() if k!=key)
        change = old[key]!=now[key]
        change[:,reg["params"]] = False
        assert not change.any()
        net = policy(path/"weights.pt","cpu")
        out = net.head(z["head"][first])
        gap = out[rows,a[first]]-out[rows,alt]
        select = out.argmax(1)
        outdiff = oldgap-gap
        tag = f'{p["method"]}-{p["lesson"]}-{p["seed"]}'
        results[tag] = dict(weights=p["weights"],gap=gap.tolist(),choice=select.tolist(),
            closer=int((outdiff>0).sum()),further=int((outdiff<0).sum()),unchanged=int((outdiff==0).sum()),
            median_improvement=float(outdiff.median()),largest_improvement=float(outdiff.max()),
            new_preferred=int((select==alt).sum()),other=int(((select!=a[first])&(select!=alt)).sum()))
    assert len(results)==16
    avg = {t:{k:statistics.fmean(d[k] for d in items) for k in ("reach","close")} for t,items in masses.items()}
    course.register(OUT,dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),reference=digest(BANK/"0"/"result.json"),
        registration=digest(TRIAL/"registration.json"),source=digest(TRIAL/"complete.json"),
        helper=digest(HERE/"service_firstchange179.py"),selected=sites,branches=results,expected=avg,
        scope="First known alternative inside the first cycle, with original logit gap <=0.1. "
        "Matched train inputs even when the new policy would not visit that state. "
        "Expected close is total probability of the first command change being a known such alternative inside the cycle."))
    print("visible",sum(x["service_visible"] for x in sites),"median gap",float(oldgap.median()))
    print("T, reach, close",[(t,round(v["reach"],4),round(v["close"],4)) for t,v in avg.items()])
    for k in ("closer","further","unchanged","new_preferred","other"):
        print(k,sum(v[k] for v in results.values()))
    print("medians",[(k,v["new_preferred"],round(v["median_improvement"],5)) for k,v in results.items() if "-within-" in k])


if __name__=="__main__":
    main()
