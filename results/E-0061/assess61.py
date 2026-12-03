"""H03 held conditional address discrimination; registered paired dev comparisons H03/H05."""
from collections import Counter
import multiprocessing as mp
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from actor61 import Actor, np, torch
from common61 import HERE,RUNS,begin,lines,read,sha,setup,write
from examples61 import Examples
from roll61 import evaluate


def compare(current,reference):
    a={r["name"]:r for r in lines(current)}
    b={r["name"]:r for r in lines(reference)}
    assert a.keys()==b.keys() and len(a)==100
    return dict(gains=[n for n in sorted(a) if a[n]["success"]>b[n]["success"]],
                losses=[n for n in sorted(a) if a[n]["success"]<b[n]["success"]],
                changed=[n for n in sorted(a) if a[n]["moves"]!=b[n]["moves"]],
                stops=Counter(r["status"] for r in a.values()),
                longest_increases=sorted([(a[n]["steps"]-b[n]["steps"],n,a[n]["status"],b[n]["status"])
                    for n in a if a[n]["steps"]>b[n]["steps"]],reverse=True)[:10])


def credit(delta):return (delta>0).astype(float)+.5*(delta==0)


def sliced(data,metrics):
    meta=data.meta
    ordinary=(meta[:,6]==0)&(meta[:,7]==0)&(meta[:,8]==0)
    eligible=data.legal[data.state].sum(1)>1
    masks={"all":np.ones(len(meta),bool),"nonterminal_ordinary":ordinary,
           "ordinary_with_alternative_action":ordinary&eligible,"radius_1_4":meta[:,3]<=4,
           "radius_over_4":meta[:,3]>4,**{f"h{h}":meta[:,1]==h for h in (4,12,32)}}
    out={}
    for name,mask in masks.items():
        group=data.ep[mask]
        counts=np.bincount(group,minlength=len(data.rows))
        present=counts>0
        scores={}
        for key,vals in metrics.items():
            use=mask & np.isfinite(vals)
            ids=data.ep[use]
            n=np.bincount(ids,minlength=len(data.rows));sel=n>0
            totals=np.bincount(ids,weights=vals[use],minlength=len(data.rows))
            scores[key]=dict(maps=int(sel.sum()),pairs=len(ids),
                             mean=float((totals[sel]/n[sel]).mean()) if sel.any() else None)
        out[name]=dict(maps=int(present.sum()),pairs=int(mask.sum()),map_scores=scores)
    return out


def held(out):
    data=Examples("held");assert len({r["name"] for r in data.rows})==200
    legal=data.legal[data.state].copy()
    a=data.pair_actions.astype(int);order=np.arange(len(a))
    legal[order,a]=False
    rng=np.random.default_rng(61008)
    other=np.argmax(np.where(legal,rng.random(legal.shape),-1),axis=1)
    ok=legal.any(1)
    metrics={"closer_goal":credit(data.meta[:,10]-data.meta[:,9])}
    for arm in "AB":
        net=Actor().eval()
        net.load_state_dict(torch.load(RUNS/"H02t"/f"{arm}-2400.pt",weights_only=True,map_location="cpu"))
        scores=[]
        with torch.no_grad():
            for i in range(0,len(a),256):
                scores.append(net.scores(torch.from_numpy(data.q[i:i+256])).numpy())
        scores=np.concatenate(scores)
        delta=scores[:,0]-scores[:,1]
        metrics[arm]=credit(delta[order,a])
        metrics[arm+"_other_action"]=np.where(ok,credit(delta[order,other]),np.nan)
        metrics[arm+"_original_eligible"]=np.where(ok,metrics[arm],np.nan)
    np.savez_compressed(out/"pair-results.npz",meta=data.meta,episode=data.ep,action=a,other=other,eligible=ok,**metrics)
    write(out/"pair-maps.json",[r["name"] for r in data.rows])
    write(out/"held.json",sliced(data,metrics))


def main():
    import sys
    phase=sys.argv[1]
    if phase not in ("H03","H05"):raise ValueError(phase)
    out=begin(phase,{HERE/f for f in ("assess61.py","common61.py","roll61.py","examples61.py")})
    setup()
    if phase=="H03":held(out)
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        if phase=="H03":
            scores={arm:evaluate(pool,out,arm,RUNS/"H02t"/f"{arm}-2400.pt") for arm in "AB"}
            write(out/"paired.json",dict(A_vs_B=compare(out/"A.jsonl",out/"B.jsonl"),
                 A_vs_initial=compare(out/"A.jsonl",RUNS/"H00/initial.jsonl"),B_vs_initial=compare(out/"B.jsonl",RUNS/"H00/initial.jsonl")))
            return
        n=read(HERE/"budget.json")["N"]
        choices=[(read(RUNS/"H03/A-score.json"),0,RUNS/"H02t/A-2400.pt",RUNS/"H03/A.jsonl")]
        for count in (n//2,n):
            weights=RUNS/"H04t"/f"u-{count:05d}.pt"
            s=evaluate(pool,out,f"rl-{count}",weights)
            choices.append((s,count,weights,out/f"rl-{count}.jsonl"))
        summary,count,weights,ref=min(choices,key=lambda item:(-item[0]["score"],item[0]["success_steps"],item[1]))
        (out/"selected.pt").write_bytes(weights.read_bytes())
        write(out/"selection.json",dict(count=count,score=summary["score"],weights=sha(weights),source=weights.relative_to(HERE).as_posix(),
                reference=ref.relative_to(HERE).as_posix(),trace_hash=sha(ref)))
        write(out/"paired.json",{f"{k}_vs_prepared":compare(out/f"rl-{k}.jsonl",RUNS/"H03/A.jsonl") for k in (n//2,n)})


if __name__=="__main__":main()
