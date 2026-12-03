from collections import Counter
import hashlib,json,sys
from common import HERE,rows,env,step,w9,Status,snapshot,write,read,sha,legal,MOVES
from domain import allowed_state,core,exact,best
def key(v,old):return hashlib.sha256(json.dumps([snapshot(v),old],separators=(",",":")).encode()).hexdigest()
def true_set(e):
    v=e.view;x,y=v.position;field=e._lengths["F"]
    return [a for a in legal(v) if field[(x+MOVES[a].value[0],y+MOVES[a].value[1])]==v.fuel_distance-1]
def trace(row,policies,pre=None):
    found={};routes={};remainder=list(policies)
    while remainder:
        e=env(row);old=(None,None);prefix="";same=set(remainder);leader=remainder[0];states=[];seen=set();inter=[];hit=False
        while e.status is Status.RUNNING and e.steps<100:
            v=e.view;own=w9(v,old);actions=dict.fromkeys(same,own)
            if allowed_state(v,old):
                h=key(v,old);truth=true_set(e);assert truth
                gp,mask,leg,rev,q,_,_,_=core(v,old);p=exact(v,old,gp,rev)
                if "teacher" in same and own not in truth:
                    eligible=mask.copy();eligible[:]=False;eligible[truth]=mask[truth]
                    if eligible.any():actions["teacher"]=best(q,p,eligible)
                if "learner" in same:
                    from learner import prediction,choose
                    pp=prediction(v,old,pre);actions["learner"]=choose(v,old,pp,.15)
                if h not in seen and len(states)<16:
                    record=dict(key=h,step=e.steps,word=prefix,obs=snapshot(v),old=old,truth=truth,own=own,legal=legal(v))
                    found.setdefault(h,record);states.append(h);seen.add(h)
            a=actions[leader];same={m for m in same if actions[m]==a}
            if a!=own:inter.append(e.steps)
            old=step(e,a);prefix+=str(a);x,y=e.position
            if e.level.grid[y][x]=="F":hit=True;break
        for name in same:routes[name]=dict(actions=prefix,states=states,interventions=inter,F=hit,status=e.status.name)
        remainder=[m for m in remainder if m not in same]
    return dict(geometry=row["geometry"],name=row["name"],observations=found,policies=routes)
def main(i):
    assert 201<=i<=232
    names=["w9","teacher"] if i<=216 else ["w9","learner"]
    ref=read(HERE/"preliminary.json") if i>216 else None;c=Counter();manifest=[]
    for row in rows(i):
        p=HERE/f"samples-{i}"/(row["name"]+".json")
        if not p.exists():write(p,trace(row,names,ref))
        z=read(p);assert z["geometry"]==row["geometry"] and set(z["policies"])==set(names);obs=z["observations"]
        c["maps"]+=1;c["critical_maps"]+=bool(obs);c["states"]+=len(obs);c["native_states"]+=len(z["policies"]["w9"]["states"])
        c["intervention_maps"]+=bool(z["policies"][names[1]]["interventions"]);c["w9_error_maps"]+=any(e["own"] not in e["truth"] for e in obs.values())
        manifest.append([row["geometry"],sha(p)])
    write(HERE/f"samples-{i}.json",dict(counts=c,files=manifest));print(i,c,flush=True)
if __name__=="__main__":
    for arg in sys.argv[1:]:main(int(arg))
