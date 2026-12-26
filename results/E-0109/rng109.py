"""Sampler-only check. No fitting and no access to the evaluator. Hold native, anchors, S38 labels and offsets fixed, swap only discarded strata."""
from compare109 import *
from additional109 import base_layout
def load(arm):
    nfam,f,b=base_layout(arm,"native")
    tasks=train_rows()
    inv=K/"second"/arm
    meta=read(inv/"result.json")
    by=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    i=0
    for t,row in tasks.items():
        z=read(filesame(inv/"tasks"/(t+".json"),meta["files"][t]))
        for tag in z["tags"]:
            sort="anchor" if tag["kind"]=="anchor" else tag["winner"]
            by[sort][row["family"]][t].append(i)
            i+=1
    strata={k:[[a[t] for t in sorted(a)]for _,a in sorted(c.items())] for k,c in by.items()}
    y=read(K/"side"/arm/"result.json")
    side=[]
    for truth in (True,False):
        grouped=defaultdict(list)
        for j,r in enumerate(y["parents"]):
            if r["helpful"]==truth:grouped[r["family"]].append(j)
        side.append([grouped[f] for f in sorted(grouped)])
    return (f,b,int(b[-1]),strata),int(b[-1])+i,side
def main():
    ns=dict(np=np,BATCH=96)
    extract(source("elite_initializer.py"),["draw"],ns)
    ns["base_draw"]=ns["draw"]
    extract(source("paired_policy_student.py"),["draw"],ns)
    ns["paired"]=SimpleNamespace(draw=ns["draw"])
    extract(source("side_passage_student.py"),["draw"],ns)
    opts={a:load(a)for a in ARMS}
    def simulate(base,swap):
        (f,b,w,p),offset,side=opts[base]
        s=opts[swap][0][-1]
        q=(f,b,w,dict(p,old=s["old"],new=s["new"]))
        rng=np.random.default_rng(SEED)
        indices=np.stack([ns["draw"](rng,(q,offset,side),None) for i in range(2048)]).astype("<i8")
        check(np.all(indices[:,72:]>=offset) and np.all(indices[:,:48]<w),"Slots")
        return indices,rng.bit_generator.state
    out={}
    for a in ARMS:
        v,state=simulate(a,a)
        actual=read(BR/("S38-"+a)/"closed.json")
        check(sha(v.tobytes())==actual["points"]["2048"]["draws"],"Draws")
        for t in ARMS:
            if a==t:continue
            u,end=simulate(a,t)
            pos=np.argwhere(v!=u)
            out[a+"_"+t]=dict(changed=int((v!=u).sum()),first_index=([int(i)+1 for i in pos[0]] if len(pos) else None),
               per_slice=[int((u[:,i:j]!=v[:,i:j]).sum()) for i,j in [(0,48),(48,72),(72,96)]],
               rng_equal=state==end,observed=sha(v.tobytes()),hypothetical=sha(u.tobytes()))
            print(a,t,out[a+"_"+t]["per_slice"],out[a+"_"+t]["rng_equal"])
    bind(OUT/"rng.json",dict(code=digest(Path(__file__)),rows=2048,seed=SEED,change="Only the two discarded teacher decision strata differ. Native, anchors and final side sampling fixed.",results=out))
if __name__=="__main__":main()
