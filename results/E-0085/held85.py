from collections import defaultdict
from addressed85 import decode,graph,normalized
from common85 import (INDEX,J01,MOVES,RUN,BlindView,admitted,append,np,output,read,save,sha,torch)
from fit85 import Dataset
from mass_policy import Encoder
from native85 import build
from policy import edges
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


SYMBOL=np.array(list(" ?#.FRB"))


def current(memory,window,raw):
    def decode_rows(a):
        return tuple("".join(row) for row in SYMBOL[a])
    x,y,dx,dy,fuel,repair,m,ok=map(int,raw)
    return BlindView(decode_rows(memory),decode_rows(window),(x,y),dx,dy,
                     fuel if fuel>=0 else None,repair if repair>=0 else None,
                     MOVES[m] if m>=0 else None,bool(ok) if ok>=0 else None)


def certified(memory,position,goal):
    h,w=memory.shape
    s,t,l,r=edges(h,w)
    pos=position[1]*w+position[0]
    gid=goal[1]*w+goal[0]
    kind=memory.ravel().copy()
    kind[gid]=6
    bounds=[]
    for known in (True,False):
        road=(kind>2) if known else (kind!=2)
        keep=road[s]&road[t]&road[l]&road[r]
        fields=[]
        for avoid_goal in (False,True):
            use=keep & ((s!=gid)&(t!=gid)) if avoid_goal else keep
            g=csr_matrix((np.ones(int(use.sum()),np.uint8),(s[use],t[use])),shape=(h*w,h*w))
            fields.append(shortest_path(g,indices=pos,unweighted=True))
        bounds.append(fields)
    return [(np.isfinite(u)&(u==v)) for u,v in zip(*bounds)]


def main():
    torch.set_num_threads(1)
    out=output("AP03")
    d=Dataset({"held"})
    assert len(d.names)==400
    index=read(admitted(INDEX))
    model=build()
    source=Encoder(model.service)
    totals=defaultdict(list)
    modes=("single","independent","joint")
    with torch.no_grad():
        for mi,(i,positions) in enumerate(d.sources):
            entry=index[i]
            xp=J01/entry["observed"]
            if sha(xp)!=entry["xsha"]:
                raise ValueError("observer inputs changed")
            l,_=d.map_ranges[mi]
            with np.load(xp) as obs:
                snapshots={k:obs[k][positions] for k in ("memory","window","observation")}
            map_scores=defaultdict(list)
            for j,obsid in enumerate(range(l,l+len(positions))):
                memory=snapshots["memory"][j]
                view=current(memory,snapshots["window"][j],snapshots["observation"][j])
                lo,hi=d.query_ranges[obsid]
                q=d.arrays["target"][lo:hi]
                local=d.arrays["local"][obsid]
                legal=d.arrays["legal"][obsid]
                def copied(key):
                    return torch.from_numpy(d.arrays[key][obsid]).unsqueeze(0).expand(len(q),*d.arrays[key].shape[1:])
                mix,probs=model.route(copied("local"),copied("overview"),copied("scalar"),torch.from_numpy(q))
                weights,pr=mix.softmax(-1).numpy(),probs.softmax(-1).numpy()
                preds={m:normalized(decode(local,weights,pr,q,m),legal).argmax(-1) for m in modes}
                _,_,public,_,sites=source.encode(view)
                bysite=dict(zip(sites,public))
                px,py=view.position
                h,w=memory.shape
                ids=(q[:,1].astype(int)+py)*w+q[:,0].astype(int)+px
                preds["public"]=np.array([bysite[s] for s in ids])
                truth=d.arrays["mask"][lo:hi]
                c=certified(memory,view.position,(px+view.dx,py+view.dy))
                short=np.array([c[int(t[6]==0)][s] for t,s in zip(q,ids)])
                correct={m:truth[np.arange(len(q)),p].tolist() for m,p in preds.items()}
                for m,good in correct.items():
                    map_scores[m].extend(good)
                append(out/"queries.jsonl",dict(name=entry["name"],family=entry["family"],
                       observation=int(positions[j]),sites=ids.tolist(),certified=short.tolist(),
                       alternatives=truth.sum(-1).tolist(),legal_choices=int(legal.sum()),
                       predictions={m:p.tolist() for m,p in preds.items()},correct=correct))
            for m,values in map_scores.items():
                totals[m].append(float(np.mean(values)))
            append(out/"maps.jsonl",dict(name=entry["name"],family=entry["family"],
                   accuracy={m:float(np.mean(v)) for m,v in map_scores.items()}))
    scored=read(out/"maps.jsonl")
    by_family={f:{m:float(np.mean([r["accuracy"][m] for r in scored if r["family"]==f]))
                  for m in totals} for f in sorted({r["family"] for r in scored})}
    summary=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for row in read(out/"queries.jsonl"):
        for j,c in enumerate(row["certified"]):
            groups=["all","certified" if c else "uncertified",
                    "one-legal" if row["legal_choices"]==1 else "multiple-legal",
                    "one-shortest" if row["alternatives"][j]==1 else "multiple-shortest"]
            for m,ok in row["correct"].items():
                for g in groups:
                    summary[g][m][0]+=int(ok[j])
                    summary[g][m][1]+=1
    save(out/"result.json",dict(maps=len(scored),accuracy={m:np.mean(v).item() for m,v in totals.items()},
                                by_family=by_family,per_query=summary))


if __name__=="__main__":
    main()
