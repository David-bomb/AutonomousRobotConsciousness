"""Select small observed-state routing rules on complete paired training trips."""
from itertools import combinations
import argparse
import json
from shared import HERE,MOVES,np,rows,make_env
from service_choice import route_context
from fit import read,write

def fit(args):
    known={r["geometry"]:r for r in rows("fit")[0]}
    combined={}
    for f in args.inputs:
        for r in read(f):
            if r["geometry"] not in combined:combined[r["geometry"]]=r
            else:
                rec=combined[r["geometry"]];assert rec["reference"]["actions"]==r["reference"]["actions"]
                rec["results"].update(r["results"])
    opts=list(set.intersection(*(set(r["results"]) for r in combined.values())));opts.sort()
    if any(r.get("bank")=="large" for r in combined.values()):
        known.update({r["geometry"]:r for r in rows("large")[0]})
    xs=[];ys=[];gs=[];changes=[]
    for r in combined.values():
        ref=r["reference"];fst=ref["first"]
        if not fst or fst["kind"]!="F":continue
        env=make_env(known[r["geometry"]])
        for a in ref["actions"][:fst["step"]]:env.step(MOVES[int(a)])
        xs.append(route_context(env.view));gs.append(r["geometry"])
        ys.append([int(r["results"][o]["status"]=="SUCCESS")-int(ref["status"]=="SUCCESS") for o in opts])
        changes.append([len(r["results"][o]["changes"]) for o in opts])
    x=np.asarray(xs);y=np.asarray(ys);changed=np.asarray(changes)
    edges=[[0,6,20,40],[0,10,25,45],[-12,0,12,25],[12,22,35,45],[20,35,50,65],[],[4,10,20,32]]
    tests=[(j,lo,hi) for j,vals in enumerate(edges) for b in vals for lo,hi in [(-999,b),(b,999)]]
    for tag,cost,complexity in (("simple",1.4,.45),("guarded",2.8,.38)):
        rules=[];best=None
        for cuts in [()]+[(t,) for t in tests]+[v for v in combinations(tests,2) if v[0][0]!=v[1][0]]:
            m=np.ones(len(x),dtype=bool)
            for i,lo,hi in cuts:m&=(lo<=x[:,i])&(x[:,i]<=hi)
            if m.sum()<5:continue
            for j,o in enumerate(opts):
                win=int((y[m,j]>0).sum());loss=int((y[m,j]<0).sum())
                score=win-cost*loss-complexity*len(cuts)
                edits=int(changed[m,j].sum())
                order=(score,-loss,-len(cuts),-int((changed[m,j]>0).sum()) if args.sparse else 0,
                       -edits if args.sparse else 0,int(m.sum()),-j)
                if win and score>0 and (best is None or order>best[0]):
                    best=order,dict(expert=o,bounds=list(cuts),fit_gain=win,fit_loss=loss,fit_maps=int(m.sum()),fit_changes=edits)
        if best:rules.append(best[1])
        model=dict(type="composed",rules=rules,repair=None,
                   training=dict(maps=len(xs),experts=opts,sources=args.inputs))
        if args.repair:
            fn,_,thr=args.repair.partition("@");q=json.loads((HERE/fn).read_bytes())
            if thr:q["threshold"]=float(thr)
            model["repair"]=q
        write("combined-"+args.out+"-"+tag+".json",model);print(tag,rules,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--repair");p.add_argument("--sparse",action="store_true");p.add_argument("inputs",nargs="+")
    fit(p.parse_args())
