"""OP06d. Intervene on the second intention while holding the executed first option fixed."""
from collections import Counter
import copy
from functools import lru_cache
import time
import traceback
import numpy as np
from run import R,D,OUT,Environment,Status,BlindView,MOVES,Policy,init,bank,cached,split,read,save,outcome,append,pool,rows,sha,source
from policy_impl import local_legal,public_key,steer
from forks import suffix
GROUPS=("policy","stress")
def sample():
    pins=read("split-sha.json");absent=set(sum(split().values(),[]))
    import json
    for exp,pin in pins["ancestors"].items():
        f=R/"results"/exp/"runs/split.json";assert sha(f)==pin
        absent.update(sum(json.loads(f.read_bytes()).values(),[]))
    allowed=[n for n in bank("T01") if n not in absent]
    ids=[allowed[i] for i in np.random.default_rng(82006).permutation(len(allowed))[:192]]
    assert len(set(ids))==192 and not (set(ids)&absent)
    save("OP06d-split.json",ids);save("OP06d-split-sha.json",dict(split=sha(OUT/"OP06d-split.json"),parent=pins,bank=sha(source("T01"))))
    return ids
def one(case):
    scene=Environment(case[2]);actor=Policy(cached("before.pt"));used=set();saved={};moves=[]
    c=Counter(unique=0,cover=0,policy=0,stress=0)
    @lru_cache(maxsize=512)
    def base(v):return actor.features(v,("base",))[0]
    while scene.status is Status.RUNNING:
        v=BlindView.observe(scene.view);i=scene.steps
        if (i<40 or (40<=i<=120 and i%8==0)) and v not in used:
            used.add(v);c["unique"]+=1
            b,opts,info=actor.features(v,("long",))
            if info is not None:
                c["cover"]+=1;z=info["long"];co=opts["long"][0]
                candidates=[int(a) for a in np.flatnonzero(local_legal(v)) if z.cond[a]-z.opened[a]>1e-10 and len(set(z.rules[a].values()))==2 and z.fraction[a]>0]
                stress=max(candidates,key=lambda a:z.cond[a]-z.opened[a]) if candidates else None
                for group,a in (("policy",co if co in candidates else None),("stress",stress)):
                    if a is None:continue
                    c[group]+=1
                    if group not in saved:
                        saved[group]=(copy.deepcopy(scene),a,z)
        else:b=base(v)
        moves.append(b);scene.step(MOVES[b])
    base_rec=outcome(case,scene,moves);base_rec["counts"]=dict(c)
    logs=[];completed={}
    for group in GROUPS:
        if group not in saved:continue
        root,a,z=saved[group];identity=(root.steps,a)
        if identity in completed:
            logs.append(dict(**completed[identity],group=group));continue
        trunk=copy.deepcopy(root);prefix=[];previous=None
        def block(env,intent,n,prev,literal):
            path=[]
            for j in range(n):
                if env.status is not Status.RUNNING:break
                v=BlindView.observe(env.view);cmd=intent if literal and j==0 else steer(v,intent,prev)
                env.step(MOVES[cmd]);prev=v.position if env.moved else None;path.append(cmd)
            return path,prev
        prefix,previous=block(trunk,a,3,None,True)
        live=trunk.status is Status.RUNNING;key=public_key(BlindView.observe(trunk.view)) if live else None
        support=(key in z.rules[a]) if live else None
        op=int(z.one[a]);condition=z.rules[a].get(key,op)
        by={}
        for intent in sorted({op,condition}):
            env=copy.deepcopy(trunk);second,_=block(env,intent,5,previous,False);allmoves=[*prefix,*second]
            while env.status is Status.RUNNING:
                cmd=base(BlindView.observe(env.view));env.step(MOVES[cmd]);allmoves.append(cmd)
            by[intent]=dict(**suffix(env,root,allmoves),second=second)
        x,y=by[condition],by[op]
        assert x["moves"].startswith("".join(map(str,prefix))) and y["moves"].startswith("".join(map(str,prefix)))
        if not support or condition==op:assert x==y
        row=dict(name=base_rec["name"],family=base_rec["family"],step=root.steps,root_action=a,
                 actual_root=list(root.position),post_position=list(trunk.position),prefix=prefix,live=live,key=key,supported=support,
                 open_intent=op,conditional_intent=condition,open_value=float(z.opened[a]),conditional_value=float(z.cond[a]),
                 rule=[[list(k),b] for k,b in z.rules[a].items()],fraction=z.fraction[a],
                 teacher=dict(fuel=root.fuel,health=root.health,phase=root.steps%2,limit=root.limit),
                 open=y,conditional=x)
        completed[identity]=row;logs.append(dict(**row,group=group))
    return base_rec,logs
def summary():
    base=rows(OUT/"OP06d-base.jsonl");rr=rows(OUT/"OP06d-forks.jsonl") if (OUT/"OP06d-forks.jsonl").exists() else []
    assert len(base)==len({x["name"] for x in base})==192
    sections={}
    for g in GROUPS:
        chosen=[v for v in rr if v["group"]==g]
        changed=[v for v in chosen if v["open_intent"]!=v["conditional_intent"]]
        def rates(vs,den):
            if not den:return None
            return [sum(v["conditional"][k]-v["open"][k] for v in vs)/den for k in ("success","return")]
        sections[g]=dict(chosen=len(chosen),candidate_states=sum(v["counts"][g] for v in base),live=sum(v["live"] for v in chosen),
             supported=sum(v["supported"] is True for v in chosen),different_b=len(changed),different_option=sum(v["open"]["second"]!=v["conditional"]["second"] for v in chosen),
             different_trip=sum(v["open"]["moves"]!=v["conditional"]["moves"] for v in chosen),all_maps=rates(chosen,len(base)),
             selected=rates(chosen,len(chosen)),different=rates(changed,len(changed)),
             wins=[(v["name"],v["step"]) for v in chosen if v["conditional"]["success"]>v["open"]["success"]],
             losses=[(v["name"],v["step"]) for v in chosen if v["conditional"]["success"]<v["open"]["success"]])
    save("OP06d-summary.json",dict(maps=len(base),unique=sum(v["counts"]["unique"] for v in base),covered=sum(v["counts"]["cover"] for v in base),sections=sections))
def main():
    init();assert (OUT/"OP04-complete.json").is_file() and (D/"evaluation/fixed-root-review.md").is_file()
    assert not (OUT/"OP06d-started.json").exists();save("OP06d-started.json",dict(time=time.time()))
    try:
        use=sample();cases=bank("T01")
        with pool() as ex:
            for i,(base,rr) in enumerate(ex.imap(one,[cases[n] for n in use])):
                assert base["name"]==use[i];append("OP06d-base.jsonl",base)
                for v in rr:append("OP06d-forks.jsonl",v)
                if (i+1)%12==0:print("OP06d",i+1,flush=True)
        summary()
    except Exception:
        save("OP06d-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
    save("OP06d-complete.json",dict(time=time.time()))
if __name__=="__main__":main()
