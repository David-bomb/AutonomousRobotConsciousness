"""Audit future-event decoding and both prespecified diagnostics from saved public T01 prefixes."""
from pathlib import Path
import json
import numpy as np
from check_labels import HERE, BR, read, rows, sha

RUN=BR/"runs"
def raw(tag):
    return [(RUN/tag,r) for r in rows(RUN/tag/"maps.jsonl")]

def design(parts, arm):
    obs=[]
    truth=[]
    keys=[]
    for folder,r in parts:
        with np.load(folder/(r["name"]+".npz")) as z:
            xs,m=z[arm],z["legal"]
            for i,v in enumerate(r["labels"]):
                if v["phase2"]:
                    visible=xs[i,m[i],:]
                    obs.append(np.concatenate([visible.mean(0),visible.max(0)]))
                    truth.append(v["next_event"])
                    keys.append((r["name"],v["t"]))
    return np.array(obs,dtype=np.float64), np.array(truth), keys

def main():
    train=raw("P-P")+raw("P-A")
    diag=raw("P-X")
    assert not {r["name"] for _,r in train}&{r["name"] for _,r in diag}
    labs=[v for _,r in diag for v in r["labels"]]
    verified=read(HERE/"P-X-audit.json")["counts"]
    assert verified["rows"]==len(labs)==1600
    assert sum(l["replay"]["count"]<l["graph"]["count"] for l in labs)==verified["strict"]
    complete=[l for l in labs if l["replay"]["complete"]]
    assert len(complete)==verified["complete"]
    for arm in ("graph","replay"):
        assert sum(np.argmax(l[arm]["last"])==l["true_last"] for l in complete)==verified["complete_correct_"+arm]
        assert all(l[arm]["contains"] and not l[arm]["mandatory"]&~l["true_ever"] for l in labs)
    assert all(not l["replay"]["proved_single"] or l["replay"]["top"]==l["true_start"] for l in labs)
    future=read(RUN/"P-T/result.json")
    pairs=read(RUN/"P-T/pairs.json")
    arms={}
    for arm in ("graph","replay"):
        x,y,_=design(train,arm)
        z,t,keys=design(diag,arm)
        assert [tuple([r["name"],r["t"]]) for r in pairs]==keys
        assert np.array_equal(t,[r["true"] for r in pairs])
        with np.load(RUN/"P-T"/(arm+".npz")) as fit:
            mu=x.mean(0); sd=x.std(0); sd[sd<1e-8]=1.
            assert np.allclose(mu,fit["mean"],atol=1e-12) and np.allclose(sd,fit["std"],atol=1e-12)
            x=(x-mu)/sd; z=(z-mu)/sd
            y4=np.eye(4)[y]; bias=y4.mean(0); w=fit["weights"]
            assert np.allclose(bias,fit["bias"],atol=1e-12)
            residual=float(np.max(np.abs(x.T@(x@w+bias-y4)+w)))
            assert residual < 1e-6
            hat=(z@w+bias).argmax(1)
        assert np.array_equal(hat,[r[arm] for r in pairs])
        counts=np.zeros((4,4),int)
        np.add.at(counts,(t,hat),1)
        a=future[arm]
        assert a["train"]==len(y) and a["n"]==len(t) and a["correct"]==np.trace(counts)
        assert a["service_correct"]==sum(counts[k,k] for k in (1,2)) and a["service_n"]==counts[1:3].sum()
        arms[arm]=dict(confusion=counts.tolist(),correct=a["correct"],all=a["n"],service_correct=a["service_correct"],service_n=a["service_n"],normal_equation_error=residual)
    gains=sum(r["replay"]==r["true"]!=r["graph"] for r in pairs)
    losses=sum(r["graph"]==r["true"]!=r["replay"] for r in pairs)
    result=dict(pairs=len(pairs),strict=verified["strict"],last_denominator=verified["complete"],
                last_graph=verified["complete_correct_graph"],last_replay=verified["complete_correct_replay"],
                arms=arms,gain=gains,loss=losses,source_sha=sha(RUN/"P-T/pairs.json"))
    with (HERE/"P-T-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
