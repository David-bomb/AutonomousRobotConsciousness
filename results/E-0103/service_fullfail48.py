"""Охват замены одного хода во всех первых наблюдениях проигранных учебных поездок."""
from pathlib import Path
import numpy as np
import torch
from protocol import HERE,digest,course,read
from service_post48 import rows_of,mask
from service_postcredit48_v2 import data_of,BANK,SOURCE
from service_beforecycle48 import verified as cyclic,OUT as CYCLIC
from service_nocycle48 import verified as linear,OUT as LINEAR
from service_nativefork48 import verified as junction,select as junctions,OUT as FORK
from service_cycle48 import OUT as TRIAL
from frontier_data import FOLDER
from policy_impl import MOVES
from maze.grid import destination

OUT=HERE/"fullfail48"

def registration():
    return dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        sources={q.name:digest(q/"result.json")for q in (BANK/"0",FORK,TRIAL,CYCLIC,LINEAR)},
        methods={k:digest(HERE/f"service_{k}.py") for k in ("nativefork48","post48","postcredit48_v2","nocycle48","beforecycle48","cycle48")},
        design="All seven single-action substitutions on the 587 failures, in order until the full public observation first repeats. Original sparse returns on the 373 wins, no imputation of unseen actions. CPU audit of existing native training data. No conversion of successful counterfactuals into unassisted wins.")

def assembled():
    z,(a,b,r),rescue=data_of(0)
    n=len(a)
    fail=z["won"]==0
    assert n==42941 and int(fail.sum())==23902
    raw,(a2,b2,f),at,alt=junction()
    assert all(torch.equal(raw[k],z[k]) for k in z)
    assert torch.equal(a2,a)and torch.equal(b2,b)
    _,_,_,_,extra=junctions(z)
    old=torch.from_numpy(mask({k:v.numpy()for k,v in z.items()}))
    linked=old|torch.from_numpy(extra)
    was=cyclic()
    now=linear()
    separate=torch.zeros(960,dtype=torch.bool)
    for t in read(TRIAL/"parents.json"):
        separate[t["index"]]=bool(t["period"])
    cycle=separate[z["index"]]
    no=fail&~cycle
    alt=fail[:,None]&(torch.arange(8)!=a[:,None])
    assert separate.sum()==196 and not (cycle&~fail).any()
    assert int(alt.sum())==167314 and int(alt[cycle].sum())==60683
    assert torch.equal(was[~cycle],r[~cycle]) and torch.equal(now[~no],f[~no])
    assert torch.equal(was[old],r[old]) and torch.equal(now[linked],f[linked])
    result=torch.where(cycle[:,None],was,torch.where(no[:,None],now,r))
    assert torch.equal(result[fail[:,None]&linked],f[fail[:,None]&linked])
    assert torch.equal(result[~alt],r[~alt])and torch.isfinite(result).all()
    assert ((result==0)|((result>=.85)&(result<=1))).all()
    return z,(a,b,result),alt,old,linked,cycle

def verified():
    receipt=read(OUT/"result.json")
    assert read(OUT/"registration.json")==registration()
    assert receipt["registration"]==digest(OUT/"registration.json")
    assert receipt["returns"]==digest(OUT/"returns.npy")
    z,(a,b,r),alt,old,linked,cycle=assembled()
    assert np.array_equal(r.numpy(),np.load(OUT/"returns.npy",allow_pickle=False))
    return z,(a,b,r)

def allowed_from_view(z):
    native,rows,tapes,_=rows_of(0)
    assert native==rows and len(rows)==len(tapes)==960
    allowed=np.zeros((len(z["action"]),8),dtype=bool)
    ids=z["index"].numpy()
    acts=z["action"].numpy()
    lengths=np.bincount(ids)
    pos=0
    for i,(row,t) in enumerate(zip(rows,tapes,strict=True)):
        if not t["success"]:
            sim=course.CourseRide(row)
            seen=set()
            for j,c in enumerate(t["commands"]):
                if j<lengths[i]:
                    v=sim.view()
                    assert v not in seen and int(c)==acts[pos+j]and ids[pos+j]==i
                    seen.add(v)
                    allowed[pos+j]=[destination(v.window,(1,1),move)is not None for move in MOVES]
                elif j==lengths[i]:
                    assert sim.view() in seen
                assert sim.step(int(c))[1]==(j+1==t["steps"])
            assert sim.record()==t
        pos+=lengths[i]
    assert pos==len(ids)
    return torch.from_numpy(allowed)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    z,(a,b,r),alt,old,linked,cycle=assembled()
    good=(r>0)&alt
    first=z["step"][:,None]==0
    q=z["q"]
    gap=q.max(1,keepdim=True).values-q
    order=torch.argsort(q,dim=1,descending=True,stable=True)
    rank=order.argsort(1)+1
    assert torch.equal(order[:,0],a)
    valid=allowed_from_view(z)
    owner=z["index"]
    def parents(t):return set(owner[t.any(1)].tolist())
    allp=parents(good)
    oldp=parents(good&old)
    assert len(oldp)==248 and int((good&old).sum())==1355
    def describe(eligible):
        e=eligible&alt
        g=good&e
        w=parents(g)
        return dict(trials=int(e.sum()),positive=int(g.sum()),sites=int(g.any(1).sum()),parents=len(w),
                    added=len(w-oldp),missing=len(allp-w),first=len(parents(g&first)),later=len(parents(g&~first)),
                    collision=int((g&~valid).sum()),cycle=len(parents(g&cycle[:,None])))
    tests={"all":alt,"cycle":cycle[:,None],"no_cycle":~cycle[:,None],"initial":old,"with_forks":linked,
           "movement":valid,"collision":~valid,"later":~first,"first":first,"after_first_move":~first&valid,
           "after_first_collision":~first&~valid,"new":~old}
    for k in range(2,9):
        tests[f"rank_{k}"]=rank==k
        tests[f"best_{k}"]=rank<=k
    for k in (.025,.05,.1,.25,.5,1,1.5,2,4):tests[f"gap_{k}"]=gap<=k
    data={name:describe(m)for name,m in tests.items()}
    for key,source in (("cycle",CYCLIC),("no_cycle",LINEAR)):
        counts=read(source/"result.json")["counts"]["all"]
        assert data[key]["parents"]==counts["either"if key=="cycle"else"solved"]
    assert sum(data[f"rank_{k}"]["positive"]for k in range(2,9))==data["all"]["positive"]
    assert len(allp)==data["cycle"]["parents"]+data["no_cycle"]["parents"]
    course.register(OUT/"registration.json",registration())
    f=OUT/"returns.npy"
    if not f.exists():
        temp=OUT/"returns-tmp.npy"
        np.save(temp,r.numpy())
        temp.replace(f)
    assert np.array_equal(np.load(f,allow_pickle=False),r.numpy())
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),returns=digest(f),counts=data,
        limitations="Counterfactual one-command deviations only. Until the first repeat for cycles. Movements and collisions are retrospective labels, never an action filter or an input. Winner alternatives remain sparse."))
    assert torch.equal(verified()[1][2],r)
    for k in ("all","initial","with_forks","movement","collision","best_2","best_3","best_4"):print(k,data[k])
if __name__=="__main__":main()
