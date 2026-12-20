"""H-39. Preflight the late fit-state installers before a worker can change its destination.
Shape-only operations return an immutable point and never install an optimizer here.
"""
from scope112 import *
import cutlist112
import contextlib,copy,math
from unittest.mock import patch
import offline112 as fit,teach112 as teach,phasefit112 as phase,restorelinks112 as fix,linkedparams112 as params
torch=fit.torch
ENTRY=Path(__file__)
READ=fit.obtain
LOAD=fit.Fitting.restore
BUILDER=teach.teach_context
def moments(optimizer,st,allowed):
    source=st['adam'];n=st['counters']['updates']
    require(isinstance(optimizer,torch.optim.Adam) and n>0 and type(n)is int,'optimizer type')
    require(optimizer.state_dict()['param_groups']==source['param_groups'],'optimizer parameters')
    target={idx:p for group,orig in zip(optimizer.param_groups,source['param_groups'],strict=True)
             for p,idx in zip(group['params'],orig['params'],strict=True)}
    require(set(source['state'])==set(allowed)and set(allowed)<=set(target),'authorized slots')
    for idx,slot in source['state'].items():
        p=target[idx]
        require(set(slot)=={'step','exp_avg','exp_avg_sq'}and slot['step'].ndim==0 and
                slot['step'].dtype==torch.float32 and slot['step'].item()==n,'clock')
        for k in ('exp_avg','exp_avg_sq'):
            value=slot[k]
            require(p.shape==value.shape and p.dtype==value.dtype and bool(torch.isfinite(value).all()),'moment')
        require(not bool((slot['exp_avg_sq']<0).any()),'second moment')
def rng_check(st):
    saved=fit.globals_rng()
    try:
        fit.apply_rng(copy.deepcopy(st['rng']))
        require(fit.fingerprint(fit.globals_rng())==fit.fingerprint(st['rng']),'RNG roundtrip')
    finally:fit.apply_rng(saved)
def inspect_fit(obj,st,slots):
    params.binding(obj.optim,obj.net.parameters())
    fit.verify_off(st)
    live=obj.state()
    require(live.keys()==st.keys()and all(live[x].keys()==st[x].keys() for x in live),'fit schema')
    fix.atomic.fit_target(obj,st)
    require(all(bool(torch.isfinite(v).all())for v in st['net'].values()),'finite network')
    require(math.isfinite(st['history']['total'])and 0<=st['history']['nonzero']<=st['counters']['updates']<=st['counters']['draws'],'counters')
    moments(obj.optim,st,slots)
    rng_check(st)
    old=fit.globals_rng()
    try:
        dest=copy.deepcopy(obj)
        require(dest.rng is not obj.rng and dest.optim is not obj.optim and
              all(a is not b for a,b in zip(dest.net.parameters(),obj.net.parameters(),strict=True)),'shared')
        LOAD(dest,copy.deepcopy(st))
        require(fit.fingerprint(dest.state())==fit.fingerprint(st),'shadow')
    finally:fit.apply_rng(old)
def inspect_teacher(ctx,weights,st,spec):
    params.binding(ctx.optim,[ctx.delta])
    fit.verify_off(st)
    require(spec['stage']=='U46' and set(st['learned'])=={'delta'}and spec['budget']==st['queue']['i']and
        spec['initial']==fit.initial_weights(weights)and spec['initial_rng']==fit.fingerprint(fit.globals_rng()),'teacher identity')
    require(spec['previous']==dict(delta=fit.fingerprint(ctx.delta.detach()),optimizer=fit.fingerprint(ctx.optim.state_dict())),'teacher start')
    change=st['learned']['delta'];layer='head.0.weight'
    require(change.dtype==ctx.delta.dtype==weights[layer].dtype and ctx.delta.shape==change.shape==weights[layer][:,544:627].shape and
            bool(torch.isfinite(change).all()),'delta schema')
    require(st['queue']['size']==spec['inputs']['usage']['examples']==ctx.data['examples']and
            st['counters']['draws']==spec['budget']*st['queue']['size'],'teacher exposure')
    moments(ctx.optim,st,[0])
    require(ctx.optim.param_groups[0]['params'][0] is ctx.delta,'foreign teacher')
    rng_check(st)
    # Replicate just the tensor addition in materialize(), not its forward pass.
    point={**weights,layer:weights[layer].detach().cpu().clone()}
    point[layer][:,544:627]+=change.detach().cpu()
    require(fit.fingerprint(point)==fit.fingerprint(st['net']),'delta effect')
    clone,optim=copy.deepcopy((ctx.delta,ctx.optim))
    require(clone is not ctx.delta and optim.param_groups[0]['params'][0] is clone,'copy')
    with torch.no_grad():clone.copy_(change)
    optim.load_state_dict(copy.deepcopy(st['adam']))
    require(fit.fingerprint(optim.state_dict())==fit.fingerprint(st['adam']) and
            torch.equal(clone.detach().cpu(),change.detach().cpu()),'teacher optimizer')
def authenticated(record,cfg):
    meta,st=record[:2]
    require(meta['identity']==cfg and meta['parts']==fix.parts(st)and meta['weights']==fit.initial_weights(st['net']),'changed fit record')
@contextlib.contextmanager
def install(coverage,events=None):
    """The allowed Adam indices are fixed by the caller before reading the destination."""
    require(fit.obtain is phase.obtain is READ and fit.Fitting.restore is LOAD and teach.teach_context is BUILDER,'unrecognized fit')
    previous=[];teacher=[]
    def enter(*args,**kw):
        teacher.clear()
        ctx=BUILDER(*args,**kw)
        teacher.append((ctx,args[0]if args else kw['weights']))
        return ctx
    def read_fit(folder,cfg,required=True):
        previous.clear()
        rec=READ(folder,cfg,required)
        if rec:
            authenticated(rec,cfg)
            previous.append((rec[1],copy.deepcopy(rec[0]['parts']),cfg['stage'],rec[0]['semantic']))
        return rec
    def confirm(obj,st):
        require(len(previous)==1,'unauthenticated fit')
        ref,proof,k,tag=previous.pop()
        require(st is ref and fix.parts(st)==proof and k in coverage,'different fit object')
        require([i for i,p in enumerate(obj.net.parameters())if p.requires_grad]==coverage[k],'unregistered parameter set')
        inspect_fit(obj,st,coverage[k])
        LOAD(obj,copy.deepcopy(st))
        require(fix.parts(st)==proof and fix.parts(obj.state())==proof,'fit transfer')
        if events is not None:events.append(tag)
    def read_phase(folder,cfg,required=True):
        rec=READ(folder,cfg,required)
        if rec and cfg.get('stage')=='U46':
            require(teach.obtain is phase.read_fit and len(teacher)==1,'teacher bypass')
            authenticated(rec,cfg)
            ctx,weights=teacher[0];proof=copy.deepcopy(rec[0]['parts'])
            inspect_teacher(ctx,weights,phase.fitted_state(rec)[1],cfg)
            require(fix.parts(rec[1])==proof,'mutated teacher source')
            if events is not None:events.append(rec[0]['semantic'])
        return rec
    with patch.object(fit,'obtain',read_fit),patch.object(fit.Fitting,'restore',confirm),(
      patch.object(phase,'obtain',read_phase)),patch.object(teach,'teach_context',enter),(
      patch.object(torch.optim.Adam,'load_state_dict',fix.guards.independent)):
        yield
