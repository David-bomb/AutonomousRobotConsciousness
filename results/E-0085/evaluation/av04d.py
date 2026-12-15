"""Общая held-панель: восстановление правильности каждого решения по маске AP01."""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from audit85 import HERE,BR,J01,INDEX,rows,get,adj,distances,write,sha

MODES=("single","independent","joint","public")
def main():
    directory=BR/"runs/AP03"
    manifest={r["name"]:r for r in rows(BR/"runs/AP01t/index.jsonl") if r["role"]=="held"}
    queries=defaultdict(list)
    for r in rows(directory/"queries.jsonl"):
        queries[r["name"]].append(r)
    assert len(queries)==400 and set(manifest)==set(queries)
    index=rows(INDEX);records=[];strata=defaultdict(lambda:np.zeros((4,2),np.int64))
    flips=Counter()
    for name in sorted(queries):
        rec=manifest[name];z=index[rec["i"]]
        file=BR/"runs/AP01t"/rec["file"];stream=J01/z["observed"]
        assert sha(file)==rec["sha"] and sha(stream)==z["xsha"]
        goodall=[]
        with np.load(file) as s,np.load(stream) as raw:
            positions=s["sample_positions"]
            assert list(positions)==[q["observation"] for q in queries[name]]
            for j,q in enumerate(queries[name]):
                loc=positions[j];obs=raw["observation"][loc]
                x,y,dx,dy=map(int,obs[:4]);goal=(x+dx,y+dy)
                mem=raw["memory"][loc];h,w=mem.shape
                mem[goal[1],goal[0]]=6
                marker={1:"?",2:"#",3:".",4:"F",5:"R",6:"B"}
                grid=["".join(marker[int(c)] for c in r) for r in mem]
                bounds=[adj([line.replace("?",sub) for line in grid]) for sub in ("#",".")]
                lengths=[[distances(g,[(x,y)],blocked) for blocked in (None,goal)] for g in bounds]
                pick=s["slot"]==j
                requested=s["target"][pick,:2].astype(int)+[x,y]
                assert np.array_equal(requested[:,1]*w+requested[:,0],q["sites"])
                true=s["mask"][pick]
                actions=np.array([q["predictions"][m] for m in MODES]).T
                legal=s["legal"][j]
                assert legal[actions].all() and int(legal.sum())==q["legal_choices"]
                got=true[np.arange(len(true))[:,None],actions]
                assert np.array_equal(got,np.array([q["correct"][m] for m in MODES]).T)
                assert np.array_equal(true.sum(1),q["alternatives"])
                flips["joint-v-independent"]+=int((actions[:,2]!=actions[:,1]).sum())
                flips["joint-v-public"]+=int((actions[:,2]!=actions[:,3]).sum())
                for i,(p,valid) in enumerate(zip(requested,got)):
                    target=tuple(p)
                    service=int(target!=goal)
                    known=lengths[0][service].get(target); optimistic=lengths[1][service].get(target)
                    cert=known is not None and known==optimistic
                    assert cert==q["certified"][i]
                    for group in ("all","certified" if cert else "uncertified",
                                  "one-legal" if legal.sum()==1 else "multiple-legal",
                                  "one-shortest" if true[i].sum()==1 else "multiple-shortest"):
                        strata[group][:,0]+=valid;strata[group][:,1]+=1
                goodall.extend(got.tolist())
        records.append(dict(name=name,family=rec["family"],accuracy=np.mean(goodall,0).tolist()))
    summary=get(directory/"result.json")
    result={k:{m:frac[i].tolist() for i,m in enumerate(MODES)} for k,frac in strata.items()}
    for k,v in result.items():
        assert v==summary["per_query"][k]
    mean=np.mean([r["accuracy"] for r in records],0)
    assert np.allclose(mean,[summary["accuracy"][m] for m in MODES],rtol=0,atol=1e-12)
    fam={};rng=np.random.default_rng(85193);boot=np.zeros((2000,4))
    for f in sorted({r["family"] for r in records}):
        a=np.array([r["accuracy"] for r in records if r["family"]==f])
        assert len(a)==40
        fam[f]=dict(zip(MODES,a.mean(0).tolist()))
        assert np.allclose(list(fam[f].values()),[summary["by_family"][f][m] for m in MODES],atol=1e-12)
        boot+=a[rng.integers(len(a),size=(2000,40))].mean(1)/10
    paired={m:dict(delta=float(mean[2]-mean[i]),
                   interval=np.quantile(boot[:,2]-boot[:,i],[.025,.975]).tolist())
            for i,m in enumerate(MODES) if i!=2}
    write(HERE/"AV04d.json",dict(maps=400,macro=dict(zip(MODES,mean.tolist())),by_family=fam,
                               counts=result,flips=dict(flips),paired=paired,seed=85193,
                               queries_sha256=sha(directory/"queries.jsonl")))
    print("AV04d",mean,paired,flush=True)
if __name__=="__main__":
    main()

