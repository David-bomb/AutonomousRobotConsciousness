"""T01-fit only. This module owns the privileged labels and never supplies a driving command."""
import hashlib
import json
from pathlib import Path
import numpy as np
from common52 import BlindView,MOVES,Policy,Status,env_for,head,logrow,sha


def digest_view(v):
    prev=None if v.last_move is None else MOVES.index(v.last_move)
    data=(v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,prev,v.moved)
    return hashlib.sha256(json.dumps(data,separators=(",",":")).encode("ascii")).digest()


def indices(n,k):return np.linspace(0,n-1,k,dtype=int) if k else np.empty(0,int)


def write_samples(out,side,vals):
    if not vals:return None
    cols=list(zip(*vals))
    path=out/f"{side}.npz"
    np.savez_compressed(path,x=np.stack(cols[0]),b=np.stack(cols[1]),m=np.stack(cols[2]),
            lengths=np.asarray(cols[3],np.int32),moves=np.asarray(cols[4],np.int8),
            step=np.asarray(cols[5],np.int32),view_key=np.stack([np.frombuffer(k,np.uint8) for k in cols[6]]))
    return sha(path)


def observer(env):
    from oracle52 import Oracle
    return Oracle(env.level.grid,env.level.goal)


def inspect_state(oracle,env):
    return np.asarray(oracle.options(env.position,env.fuel,env.health,env.steps,env.limit),np.int32)


def collect(job):
    case,path,track,out,training=job
    out=Path(out)/case["name"];out.mkdir(exist_ok=False)
    env=env_for(case);oracle=observer(env);agent=Policy(head(path))
    actions=[];eligible=[];trace=[];first_loss=None;first_diverge=None;previous=None;proved_dead=False
    early_correct=early_n=late_correct=late_n=blocked_only=0
    fatal_blocked_only=False
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);a=MOVES.index(agent(v));x,b,mask=agent.inputs(v)
        assert mask[a]
        step=env.steps
        if first_diverge is None:
            if step>=len(track)-1 or tuple(track[step])!=env.position:
                raise RuntimeError("common prefix mismatch")
            nx,ny=track[step+1];px,py=env.position
            if MOVES[a].value!=(nx-px,ny-py):first_diverge=step
        queried=not proved_dead
        opt=inspect_state(oracle,env) if queried else np.full(8,-1,np.int32)
        positive=opt>0
        if previous is not None and queried:
            truth=int(opt[positive].min()) if positive.any() else -1
            if (previous>0 and truth!=previous-1) or (previous<0 and truth!=-1):
                raise ValueError((case["name"],step,previous,truth))
        if not positive.any():proved_dead=True
        live=mask&positive
        if positive.any() and not live.any():blocked_only+=1
        if live.any():
            good=bool(opt[a]==opt[live].min())
            if first_diverge is None or step<=first_diverge:early_n+=1;early_correct+=good
            else:late_n+=1;late_correct+=good
            if training:eligible.append((x,b,mask,opt,a,step,digest_view(v)))
        if first_loss is None and positive.any() and opt[a]<0:
            first_loss=step;fatal_blocked_only=not live.any()
        trace.append([*env.position,env.fuel,env.health,a,int(queried),
                      sum((1<<j) for j in np.flatnonzero(mask)),*opt.tolist()])
        previous=int(opt[a]);actions.append(a);env.step(MOVES[a])
    if (env.status is Status.SUCCESS and previous!=1) or (env.status is not Status.SUCCESS and previous!=-1):
        raise ValueError((case["name"],env.status,previous))
    if (env.status is Status.SUCCESS)!=(first_loss is None):raise ValueError((case["name"],first_loss,env.status))
    raw=out/"oracle-trace.npz"
    np.savez_compressed(raw,states=np.asarray(trace,np.int32))
    result=logrow(case,env,actions)
    result.update(fatal=first_loss,first_divergence=first_diverge,early_fatal=first_loss is not None and first_loss<20,
                  after_fatal=None if first_loss is None else env.steps-first_loss-1,before_n=early_n,before_optimal=early_correct,
                  after_n=late_n,after_optimal=late_correct,trace_sha=sha(raw),
                  blocked_only=blocked_only,fatal_blocked_only=fatal_blocked_only)
    if not training:return result
    k=min(16,len(eligible),len(track)-1)
    result.update(k=k,student_eligible=len(eligible),witness_eligible=len(track)-1,empty_legal_live=env.steps-len(eligible),
                  student_sha=write_samples(out,"student",[eligible[i] for i in indices(len(eligible),k)]))
    sampled=set(indices(len(track)-1,k).tolist());values=[];wa=[]
    env=env_for(case);witness_agent=Policy(head(path))
    for step,(point,nxt) in enumerate(zip(track,track[1:])):
        if tuple(point)!=env.position or env.status is not Status.RUNNING:raise ValueError("invalid native witness prefix")
        a=MOVES.index(next(m for m in MOVES if m.value==(nxt[0]-point[0],nxt[1]-point[1])))
        if step in sampled:
            v=BlindView.observe(env.view);x,b,mask=witness_agent.inputs(v);opt=inspect_state(oracle,env)
            if not mask[a] or not (1<=opt[a]<=len(track)-1-step):raise ValueError((case["name"],step,opt[a]))
            values.append((x,b,mask,opt,a,step,digest_view(v)))
        env.step(MOVES[a]);wa.append(a)
    if env.status is not Status.SUCCESS or env.position!=tuple(track[-1]):raise ValueError("invalid terminal")
    result.update(witness_sha=write_samples(out,"witness",values),witness=logrow(case,env,wa))
    return result
