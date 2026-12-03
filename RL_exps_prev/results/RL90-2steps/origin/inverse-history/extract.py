"""Re-drive actual actions and score endpoint support and ablations on identical prefixes."""
import argparse
from collections import Counter
import json
from banks import HERE,bank,save
from collect import environment
from runtime_local import np,MOVES,previous
from features import packed,ordinary
from history import distribution
MODES=("none","old","true","inv")
def extract(split):
    source=HERE/(split+"-prefixes.jsonl");records=list(map(json.loads,source.read_bytes().splitlines()))
    rows={r["geometry"]:r for r in bank(split)}
    arrays={name:[] for name in MODES};fields={s:[] for s in ("labels","mask","groups","steps","own")}
    audits=[];state=Counter()
    for group,record in enumerate(records):
        r=rows[record["geometry"]];e=environment(r);h=(None,None);truth={n:act for n,act in record["labels"]}
        start=e.position[0]+e.position[1]*len(e.view.memory[0])
        summary=dict(geometry=r["geometry"],n=0,examples=[])
        stats=Counter()
        for n,a in enumerate(record["seq"]):
            v=e.view
            if n in truth:
                result,ev=packed(v,h,MODES,(start,n))
                if ev is not None:
                    cand,loc,info,f,p,goals=ev
                    pr=distribution(ev,"inv")
                    cs=pr.sum((1,2));ts=pr.sum((0,2))
                    k=np.flatnonzero(cand[:,0]==start)
                    supported=bool(len(k) and f[k[0],n]);pred=int(cand[cs.argmax(),0]);w=len(v.memory[0])
                    def err(u):return max(abs(u%w-start%w),abs(u//w-start//w))
                    stats.update(n=1,origin_covered=int(bool(len(k))),joint_covered=int(supported),
                                 old_exact=int(info[0]==start),inv_exact=int(pred==start),
                                 old_t_exact=int(info[1]==n),inv_t_exact=int(np.argmax(ts)==n),
                                 old_xy_err=err(int(info[0])),inv_xy_err=err(pred),
                                 old_t_abs=abs(int(info[1])-n),inv_t_abs=abs(int(ts.argmax())-n),exact_search=int(info[3]),
                                 inv_weighted_t_abs=abs(float(ts@np.arange(len(ts)))-n),
                                 possibilities=int(f.sum()),centers=int(f.any(1).sum()),
                                 tight_lower=int(bool(len(k)) and cand[k[0],3]==n))
                    if not supported or ((info[0]!=start or info[1]!=n) and len(summary["examples"])<2):
                        summary["examples"].append(dict(step=n,actual=[start,n],old=[int(info[0]),int(info[1])],
                             inferred=[pred,int(ts.argmax())],supported=supported,cells=int(f.any(1).sum()),pairs=int(f.sum())))
                    mask=ordinary(v,h)[2];assert int(ordinary(v,h)[1].argmax())==a
                    for m,z in result.items():arrays[m].append(z)
                    for key,z in (("labels",truth[n]),("mask",mask),("groups",group),("steps",n),("own",a)):fields[key].append(z)
                else:stats["unresolved"]+=1
            h=previous(v);e.step(MOVES[a])
        summary.update(stats);audits.append(summary);state.update(stats)
        if (group+1)%30==0:print(split,group+1,state["n"],flush=True)
    state["maps"]=len(records)
    save(HERE/(split+"-history-audit.json"),dict(totals=dict(state),per_map=audits))
    np.savez_compressed(HERE/(split+"-features.npz"),**{k:np.array(v) for k,v in {**arrays,**fields}.items()})
    print(split,dict(state),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("split");extract(ap.parse_args().split)
