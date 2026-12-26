"""One physical intervention, with independent sign calibration and equal-count diagnostics."""
from collections import Counter
import time
from data81 import RUN,key,lines,np,read,record,write
from scale81 import logits

def variants():
    return dict(C0=0.,C1=1.,**{k:v["c"] for k,v in read(RUN/"M01/scales.json").items()})
def units(branch):return 2000*branch["success"]-min(branch["steps"],200)
def contrast(left,right):
    assert len(left)==len(right)
    diff=[a["success"]-b["success"] for a,b in zip(left,right)]
    return dict(n=len(left),gain=sum(v>0 for v in diff),loss=sum(v<0 for v in diff),net=sum(diff),
        return_units=sum(units(a)-units(b) for a,b in zip(left,right)),
        mean_return=(sum(units(a)-units(b) for a,b in zip(left,right))/(2000*len(left))) if left else None)

def analyze(out,start):
    rows=lines(out/"maps.jsonl");rules=variants()
    chosen={k:[] for k in rules};sw={k:[] for k in rules};eligible=[];choices=[]
    for i,r in enumerate(rows):
        root=r["root"];entry=dict(name=r["name"],eligible=bool(root),actions={},ties={},logit_bits={})
        if root:eligible.append(i)
        for tag,c in rules.items():
            if root:
                ids=np.asarray(root["ids"]);g=root["g"];z=logits(np.asarray(root["delta"],np.float32),g,ids,c);a=int(z.argmax())
                entry["actions"][tag]=a;entry["ties"][tag]=np.flatnonzero(z==z.max()).tolist()
                entry["logit_bits"][tag]=z.view(np.uint32).tolist()
                actual=root["branches"][str(a)]
                if a!=g:sw[tag].append(i)
            else:actual=r["base"]
            chosen[tag].append(actual)
        choices.append(entry)
    write(out/"decisions.json",choices)
    baseline=chosen["C0"];summ={}
    for tag in rules:
        rr=chosen[tag];indices=set(sw[tag]);n=len(indices)
        summ[tag]=dict(c=rules[tag],success=sum(x["success"] for x in rr),return_units=sum(units(x) for x in rr),changed=n,
            rate_all=n/len(rows),rate_eligible=n/len(eligible),stops=dict(Counter(x["status"] for x in rr)),
            versus_base=contrast(rr,baseline),on_eligible=contrast([rr[i] for i in eligible],[baseline[i] for i in eligible]),
            on_changed=contrast([rr[i] for i in sw[tag]],[baseline[i] for i in sw[tag]]),
            gained_names=[rows[i]["name"] for i in indices if rr[i]["success"]>baseline[i]["success"]],
            lost_names=[rows[i]["name"] for i in indices if rr[i]["success"]<baseline[i]["success"]])
    paired={}
    for target in ("05","15","30"):
        p,n="P"+target,"N"+target;m=min(len(sw[p]),len(sw[n]))
        balanced={};keep={}
        for tag in (p,n):
            ls=sorted(sw[tag],key=lambda i:key(8103,rows[i]["name"]))[:m]
            keep[tag]=[rows[i]["name"] for i in ls];idx=set(ls)
            balanced[tag]=[chosen[tag][i] if i in idx else baseline[i] for i in range(len(rows))]
        pairs=contrast(balanced[p],balanced[n])
        paired[target]=dict(natural=contrast(chosen[p],chosen[n]),balanced=pairs,
             natural_eligible=contrast([chosen[p][i] for i in eligible],[chosen[n][i] for i in eligible]),
             balanced_eligible=contrast([balanced[p][i] for i in eligible],[balanced[n][i] for i in eligible]),
             count=m,keep=keep,overlap=len(set(sw[p])&set(sw[n])))
    winner=max(("P05","P15","P30"),key=lambda k:(summ[k]["success"],summ[k]["return_units"],-abs(rules[k]),-int(k[1:])))
    q=paired["15"]
    write(out/"result.json",dict(n=len(rows),eligible=len(eligible),variants=summ,paired=paired,winner=winner,c=rules[winner],
         primary=(q["balanced"]["net"]>=2 and q["balanced"]["return_units"]>0) if q["count"]>=8 else None,
         seconds=time.perf_counter()-start))
