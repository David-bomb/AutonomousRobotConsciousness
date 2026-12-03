"""Execute common physical prefixes once, then fork immutable observations at each differing action."""
from copy import copy
from functools import lru_cache
from runtime import MOVES,Status,env_for,scores
from fuel_policy import adjust,applicable,raw

def drive_reference(job):
    row,options,ids,reference=job
    get=lru_cache(32000)(raw);ref=lru_cache(32000)(scores)
    results={};sim=env_for(row)
    stack=[(sim,tuple(ids),'',(None,None),None,None,None,0,None,0,True)]
    while stack:
        sim,group,trace,pair,first_f,first_r,gate,changes,intervene,before,match=stack.pop()
        while sim.status is Status.RUNNING:
            v=sim.view;t=sim.steps
            risky=None
            def effective(c):
                nonlocal risky
                if 'late_only' in c:return effective(c['late_only'])
                if 'early_only' in c:return effective(c['early_only'])
                if 'chain' in c:return any(effective(o) for o in c['chain'])
                if not applicable(v,c):return False
                if c.get('proof')=='bound' and match and reference is not None:
                    possible=get(v,('proof',tuple(pair)))[:,1]
                    if possible[int(reference['actions'][t])] or not possible.any():return False
                if any(k in c for k in ('support','launch','learned','ensemble')):
                    if risky is None:
                        state=get(v,'phase')[1]
                        if not (state[0] or state[2]):state=get(v,'prior')[1]
                        risky=not (state[0] or state[2])
                    return risky
                return True
            active=[k for k in group if options[k] is not None and effective(options[k])]
            if match and reference is not None and not active:
                a0=int(reference['actions'][t]);late=reference['activated']==t;q=None
            else:
                q,late=ref(v,pair);a0=int(q.argmax())
                if match and reference is not None:assert a0==int(reference['actions'][t])
            if late and gate is None:gate=t
            groups={}
            for k in group:
                choice=a0 if k not in active else int(adjust(v,pair,q,late,options[k],get).argmax())
                groups.setdefault(choice,[]).append(k)
            nextpair=(v.fuel_distance,v.repair_distance)
            for i,(a,members) in enumerate(groups.items()):
                fork=i+1!=len(groups)
                if fork:
                    child=copy(sim);child._memory=copy(sim._memory)
                else:child=sim
                child.step(MOVES[a]);nt=t+1
                nf=nt if first_f is None and child.refuels else first_f
                nr=nt if first_r is None and child.repairs else first_r
                changed=a!=a0
                new_before=before+int(changed and first_f is None and first_r is None)
                firstchange=t if changed and intervene is None else intervene
                newmatch=match and (reference is None or a==int(reference['actions'][t]))
                if fork:stack.append((child,members,trace+str(a),nextpair,nf,nr,gate,changes+changed,firstchange,new_before,newmatch))
                else:
                    first_f,first_r,group,trace,pair,changes,intervene,before,match=nf,nr,members,trace+str(a),nextpair,changes+changed,firstchange,new_before,newmatch
        for k in group:
            results[k]=dict(index=k,outcome=sim.status.name,steps=sim.steps,first_f=first_f,first_r=first_r,
                activated=gate,first_change=intervene,changes=changes,changes_before_contact=before,refuels=sim.refuels,
                repairs=sim.repairs,xy=sim.position,stocks=[sim.fuel,sim.health],actions=trace)
    return dict(name=row['name'],geometry=row['geometry'],results=[results[i] for i in ids])
