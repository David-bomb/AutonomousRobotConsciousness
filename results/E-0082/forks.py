"""Physical interventions only inside T01. No native state enters the actor."""
from collections import Counter
import copy
from functools import lru_cache
import numpy as np
from run import (OUT,Environment,Status,BlindView,MOVES,Policy,bank,split,cached,pool,outcome,reward,append,save,rows,sha)
from policy_impl import MODES, public_key, steer

def suffix(scene,root,moves):
    r=dict(status=scene.status.name,success=int(scene.status is Status.SUCCESS),steps=scene.steps-root.steps,
           refuels=scene.refuels-root.refuels,repairs=scene.repairs-root.repairs,moves="".join(map(str,moves)))
    assert r["steps"]==len(r["moves"])
    r["return"]=reward(r)
    return r
def describe(z):
    return dict(open=z.opened.tolist(),conditional=z.cond.tolist(),clair=z.upper.tolist(),open_intent=z.one.tolist(),
        groups=z.groups,uses_pair=z.extra,off_open_fraction=z.fraction,
        rules=[[[list(k),b] for k,b in d.items()] for d in z.rules])
def run_map(job):
    case,group=job;assert case[0]=="T01"
    net=cached("before.pt");p=Policy(net);env=Environment(case[2])
    @lru_cache(maxsize=512)
    def base(v):return p.features(v,("base",))[0]
    moves=[];seen=set();occupied=set();pending=[];counts=Counter()
    for name in ("scheduled","unique","covered","long_open","long_short","selected"):counts[name]=0
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);step=env.steps
        scheduled=step<40 or (40<=step<=120 and step%8==0)
        if scheduled:counts["scheduled"]+=1
        if scheduled and v not in seen:
            seen.add(v);counts["unique"]+=1
            b,opts,info=p.features(v,MODES,True)
            if info is not None:
                counts["covered"]+=1
                alternatives=[opts[m][0] for m in MODES]
                co,op,sc=alternatives
                flags=(co!=op,co!=sc,any(a!=b for a in alternatives))
                counts["long_open"]+=int(flags[0]);counts["long_short"]+=int(flags[1])
                kinds={j for j,value in enumerate(flags) if value}
                if kinds-occupied:
                    occupied.update(kinds);counts["selected"]+=1
                    pending.append((copy.deepcopy(env),b,opts,info))
        else:b=base(v)
        moves.append(b);env.step(MOVES[b])
    native=outcome(case,env,moves);native["counts"]=dict(counts)
    recs=[];samples=[];panels={}
    for index,(root,b,opts,info) in enumerate(pending):
        def finish(scene,path):
            while scene.status is Status.RUNNING:
                a=base(BlindView.observe(scene.view));path.append(a);scene.step(MOVES[a])
            return suffix(scene,root,path)
        first={}
        for a in sorted({b,*[o[0] for o in opts.values()]}):
            scene=copy.deepcopy(root);scene.step(MOVES[a]);first[a]=finish(scene,[a])
        ref=first[b]
        assert ref["moves"]==native["moves"][root.steps:] and ref["status"]==native["status"]
        assert ref["refuels"]+root.refuels==native["refuels"] and ref["repairs"]+root.repairs==native["repairs"]
        macro={}
        for m in MODES:
            a,x=opts[m]
            if a!=b:samples.append((x,first[a]["return"]-ref["return"],first[a]["success"]-ref["success"],m,root.steps))
            if group!="diagnostic" or index!=0:continue
            scene=copy.deepcopy(root);prev=None;path=[]
            def run_block(intent,count,literal):
                nonlocal prev
                for j in range(count):
                    if scene.status is not Status.RUNNING:break
                    pub=BlindView.observe(scene.view)
                    cmd=intent if literal and j==0 else steer(pub,intent,prev)
                    scene.step(MOVES[cmd]);prev=pub.position if scene.moved else None;path.append(cmd)
            pre,post=(1,1) if m=="short" else (3,5)
            z=info["short" if m=="short" else "long"]
            run_block(a,pre,True);active=scene.status is Status.RUNNING
            key=public_key(BlindView.observe(scene.view)) if active else None
            support=key in z.rules[a] if active else None
            second=int(z.one[a]) if m=="open" else z.rules[a].get(key,int(z.one[a]))
            run_block(second,post,False);prefix=path.copy()
            macro[m]=dict(**finish(scene,path),key=key,supported=support,intent=second,prefix=prefix)
        pos=BlindView.observe(root.view)
        rec=dict(name=native["name"],family=native["family"],step=root.steps,base=b,
                 advice={m:o[0] for m,o in opts.items()},branches=first,macro=macro,
                 public=dict(window=pos.window,memory=pos.memory,position=pos.position,dx=pos.dx,dy=pos.dy,
                    fuel_distance=pos.fuel_distance,repair_distance=pos.repair_distance,last_move=None if pos.last_move is None else pos.last_move.name,moved=pos.moved),
                 teacher=dict(fuel=root.fuel,health=root.health,phase=root.steps%2,limit=root.limit),
                 rules={k:describe(z) for k,z in info.items()})
        recs.append(rec)
        if group=="diagnostic":
            for label,z in info.items():
                stem=f"{native['name']}_{root.steps}_{label}_"
                for key in ("boards","res","u","keys","paths"):panels[stem+key]=getattr(z,key)
    return native,recs,samples,panels
def summarize(group):
    native=rows(OUT/f"OP02d-{group}-base.jsonl");rr=rows(OUT/f"OP02d-{group}-forks.jsonl")
    cnt=[n["counts"] for n in native];cover=[v for v in cnt if v["covered"]]
    rates={k:dict(pooled=sum(v[k] for v in cover)/max(1,sum(v["covered"] for v in cover)),
                  macro=float(np.mean([v[k]/v["covered"] for v in cover])) if cover else None) for k in ("long_open","long_short")}
    def pair(lhs,rhs,kind):
        scored={}
        wins=[];loss=[];steps=0
        for row in rr:
            if kind=="macro":
                if not row["macro"]:continue
                l,r=[row["macro"][m] for m in (lhs,rhs)]
            else:
                a,b=[row["advice"].get(m,row["base"]) for m in (lhs,rhs)]
                if a==b:continue
                l,r=[row["branches"][str(x)] for x in (a,b)]
            d=l["success"]-r["success"];dr=l["return"]-r["return"];n=row["name"]
            scored.setdefault(n,[]).append([d,dr]);steps+=1
            v=dict(name=n,step=row["step"],lhs=l["status"],rhs=r["status"],return_delta=dr)
            if d>0:wins.append(v)
            elif d<0:loss.append(v)
        values=np.array([np.mean(x,axis=0) for x in scored.values()]).reshape(-1,2)
        return dict(maps=len(values),states=steps,wins=wins,losses=loss,
                    map_mean=values.mean(0).tolist() if len(values) else None,all_maps=(values.sum(0)/len(native)).tolist())
    pairs={kind+"-"+lhs+"-"+rhs:pair(lhs,rhs,kind) for lhs,rhs in (("long","open"),("long","short"),("long","base"))
           for kind in (("first","macro") if group=="diagnostic" and rhs!="base" else ("first",))}
    save(f"OP02d-{group}-summary.json",dict(maps=len(native),maps_with_coverage=len(cover),totals=dict(sum((Counter(v) for v in cnt),Counter())),
           rates=rates,pairs=pairs,macro_support={m:dict(Counter(str(row["macro"][m]["supported"]) for row in rr if row["macro"])) for m in MODES}))
def OP02d():
    sets=split();cases=bank("T01")
    with pool() as ex:
        for group in ("diagnostic","fit"):
            for i in range(0,len(sets[group]),12):
                names=sets[group][i:i+12];samples=[];all_panels={}
                for name,(native,rec,ss,panels) in zip(names,ex.imap(run_map,[(cases[n],group) for n in names]),strict=True):
                    assert name==native["name"];append(f"OP02d-{group}-base.jsonl",native)
                    for row in rec:append(f"OP02d-{group}-forks.jsonl",row)
                    for x,dr,df,m,step in ss:
                        samples.append((x,dr,df));append(f"OP02d-{group}-labels.jsonl",dict(name=name,step=step,mode=m,delta=dr,finish=df))
                    all_panels.update(panels)
                f=OUT/f"OP02d-{group}-{i:04}.npz"
                np.savez_compressed(f,x=np.asarray([s[0] for s in samples],np.float32).reshape(-1,124),
                                    y=np.asarray([s[1:] for s in samples],np.float32).reshape(-1,2),**all_panels)
                append("OP02d-shards.jsonl",dict(group=group,names=names,file=f.name,sha256=sha(f),samples=len(samples)))
                print(group,i+len(names),len(samples),flush=True)
            summarize(group)
