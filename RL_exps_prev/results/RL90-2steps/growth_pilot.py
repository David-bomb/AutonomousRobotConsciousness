"""Compare fuel-direction predictions from the original constrained growth laws on real starts."""
import argparse
from collections import Counter
import json
import sys
import numpy as np
from prepare_wave3 import HERE, SURVEY, digest, encode, put
from closed_branch_pilot import source
from audit_fuel_gradient import Board
sys.path.insert(0, str(SURVEY))
from clone_wave4 import env_for
from layout_weights import draw, evidence
from growth_sampling import compatible, propose, rates, readings


def measure(i):
    path = SURVEY / "growth-pilot" / f"{i:05}.json"
    path.parent.mkdir(exist_ok=True)
    if path.is_file(): return
    row = json.loads(source()[i])
    v = env_for(row).view
    args = evidence(v,(None,None))
    raw,w,h,p,_,goal = args[:6]
    observed = bytearray(raw)
    observed[goal] = ord("B")
    b = Board(row)
    assert b.start == p and b.goal == goal
    true_moves = [[9 if q==p else b.lengths[s][q]-b.lengths[s][p] for q in b.table[p]] for s in "FR"]
    real = np.frombuffer(b.tiles.encode(),np.uint8).reshape(1,-1)
    reference = readings(real,args)
    assert compatible(reference,args)[0] and reference[0,:,2:].tolist() == true_moves
    sources = {}; native = []; logs = []; counts = []
    for family in (0,1):
        layouts, weights = propose(bytes(observed), w,h, family, 512, 291147101+family)
        values = readings(layouts,args)
        keep = compatible(values,args)
        counts.append([len(layouts), int(keep.sum())])
        sources[("dfs","branching")[family]] = rates(values[keep],weights[keep])
        native.append(values[keep]); logs.append(weights[keep])
        if i==4600:
            repeated, other = propose(bytes(observed),w,h,family,512,291147101+family)
            assert np.array_equal(layouts,repeated) and np.array_equal(weights,other)
    val = np.concatenate(native)
    weights = np.concatenate(logs)
    sources["native"] = rates(val,weights)
    sources["equal"] = rates(val,np.zeros(len(weights)))
    mixed, _ = draw(args, 32)
    public = np.frombuffer(b"".join(m for m,_ in mixed),np.uint8).reshape(len(mixed), w*h)
    val = readings(public, args)
    assert compatible(val, args).all()
    sources["mixed"] = rates(val, np.zeros(len(val)))
    put(path,encode(dict(index=i,geometry=row["geometry"],tier=row["tier"],family=row["family"],
                         counts=counts,sources=sources,true_moves=true_moves)))


def summarize(n):
    start=4600 if n==160 else 4760
    files=[SURVEY/"growth-pilot"/f"{i:05}.json" for i in range(start,start+n)]
    rows=[json.loads(p.read_bytes()) for p in files]
    assert len({r["geometry"] for r in rows})==n
    totals=Counter();errors={k:0. for k in ("equal","mixed","native")};den=0;quality={}
    for r in rows:
        s=r["sources"];nat=s["native"];mix=s["mixed"]
        for tag,a in s.items():
            q=quality.setdefault(tag,Counter())
            if a:
                q.update(available=1,draws=a["count"],sum_ess=a["ess"],at_least_four=int(a["count"]>=4))
        if not nat or nat["count"]<4:continue
        totals["supported"]+=1
        if not mix:continue
        legal=np.array(r["true_moves"][0])!=9
        if not legal.any():continue
        mask=np.flatnonzero(legal)
        truth=np.array(r["true_moves"][0])[legal]==-1
        pref=lambda k: int(mask[np.asarray(s[k]["fuel"])[legal].argmax()])
        totals["matched"]+=1
        # A difference in the deterministic action only counts if at least one assigns a strict preference.
        a,b=pref("native"),pref("mixed")
        if a!=b and (s["native"]["fuel"][a]>s["native"]["fuel"][b]+1e-9 or s["mixed"]["fuel"][b]>s["mixed"]["fuel"][a]+1e-9):
            totals["different"]+=1
        for k in errors:
            errors[k]+=float(np.square(np.asarray(s[k]["fuel"])[legal]-truth).sum())
        den+=int(legal.sum())
    from pack_selection_runs import archive
    name=f"growth-pilot-{n}";archive(name,files)
    result=dict(maps=n,coverage=quality,matched=totals,moves=den,
                brier={k:v/den for k,v in errors.items()} if den else {},
                proceed=totals["supported"]>=20 and totals["different"]>=3,
                plan=digest(HERE/"growth-sampler-plan.json"),archive=digest(HERE/(name+".zip")))
    put(SURVEY/(name+".json"),encode(result))
    print(result,flush=True)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser();p.add_argument("count",type=int,choices=(160,600));p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    if a.count==600: assert json.loads((SURVEY/"growth-pilot-160.json").read_bytes())["proceed"]
    start=4600 if a.count==160 else 4760
    with ProcessPoolExecutor(a.workers) as pool:
        for j,_ in enumerate(pool.map(measure,range(start,start+a.count),chunksize=2)):
            if j%80==79: print(j+1,flush=True)
    summarize(a.count)
