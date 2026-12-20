"""Policy-specific azimuth, rescue, wake and tune. CUDA train. Persist learned coordinates as well as materialized weights."""
from turnfit112 import *
import math
SHAPECODE=TFCODE+[Path(__file__)]
def record(t):return fingerprint(t.detach().cpu().contiguous())
def shape_functions(e,file,names,extra=None):
    ns=dict(torch=torch,np=np,SEED=95002,random=random,Counter=Counter,defaultdict=defaultdict,course=course,Navigator=Navigator,
            encode=observation,batch=batch)
    ns.update(extra or {})
    history112.extract(F/(file+'.py'),names.split(),ns)
    return SimpleNamespace(**ns)
def shape_model(e,weights,device='cuda'):
    return mknet(weights).to(device).eval().requires_grad_(False)
def view_contract(z,targets):
    i,a=z['index'],z['action']
    starts=torch.where(z['step']==0)[0];b=starts[i]
    require(torch.equal(i[starts],torch.arange(960)) and torch.equal(z['step'],torch.arange(len(i))-b),'prefix')
    r=torch.from_numpy(targets['targets'])
    return a,b,r
def wake_new(p,z,units,r,strict=True):
    actor=shape_model(None,p);x=z['head'].cuda();h=actor.head[0](x)[:,units]
    active=(h[x[:,623]==0]>0).sum(0).tolist()
    if strict:require(not any(active),'R48 later activations')
    options=shape_functions(None,'service_wake48','candidates set_weights',dict(UNITS=units,GROUPS=r['groups'],RATES=r['rates']))
    choices=options.candidates(dict(idx=z['index'].cuda(),prev=x[:,615:623],h=h),'all')
    keep=[next(c for c in choices if (c['j'],c['rate'])==(o['j'],o['rate'])) for o in r['roles']]
    require([c['unit'] for c in keep]==slots(units),'unit roles')
    before=actor.head(x);old=before.argmax(1)
    mismatch=int((old!=z['action'].cuda()).sum())
    if strict:require(not mismatch,'cached R48')
    options.set_weights(actor,keep);after=actor.head(x)
    at=x[:,623]==1
    require(torch.equal(before[at],after[at]),'W48 should preserve first logits')
    return SimpleNamespace(optim=None,materialize=lambda:actor,data=dict(choices=keep,units=units,activation=active,rows=len(x),
              mismatch=mismatch,changed=int((after.argmax(1)!=old).sum()),first=int(at.sum()),coefficients=fingerprint(actor.head[0].weight)))
def shape_context(k,p,z,targets,units,rule,strict=True,side='native'):
    if k=='W48':return wake_new(p,z,units,rule,strict)
    e=SimpleNamespace(torch=torch)
    def fixed(_,tag,z_):
        require(z_ is z and tag==('W48' if k=='N49' else k),'wrong targets')
        return view_contract(z,targets)
    ns=dict(torch=torch,np=np,SimpleNamespace=SimpleNamespace,check=require,functions=shape_functions,model=shape_model,record=record,
         fixed_returns=fixed,load=lambda *_:(z,act.summary_tensor(z)))
    history112.extract(TRACE/'fit110.py',['grad'],ns)
    history112.extract(TRACE/'late110.py',['angle','tune'],ns)
    if k=='N49':
        ctx=ns['tune'](e,k,side,p,dict(rule,units=slots(units)))
        with torch.no_grad():
            q=shape_model(e,p).head(z['head'].cuda())
            a=q.argmax(1).cpu();delta=a!=z['action'];mask=torch.from_numpy(targets['mask'])
            gaps=delta&~mask[torch.arange(len(a)),a]
            ctx.data['teacher']=dict(first=int((delta&(z['step']==0)).sum()),later=int((delta&(z['step']!=0)).sum()),
               off_mask=int(gaps.sum()),known_alternative=int((delta&~gaps).sum()),on_wins=int((delta&z['won']).sum()),
               on_losses=int((delta&~z['won']).sum()),actions=fingerprint(a),policies=side)
            require(int(delta.sum())==ctx.data['mismatch'],'mismatch')
    else:
        require(k in ('A47','S47'),'phase')
        ctx=ns['angle'](e,k,side,p,rule)
        if strict:require(ctx.data['mismatch']==0,'policy-specific actions')
    return ctx
def carry_shape(folder,arm,k,key,origin,mat,rule,units,side='native',strict=True,stop_early=None):
    seed=rule['seed'];setup(seed);b,=rule['thresholds']
    weights=origin[1]['net'];source=origin[0]['semantic']
    z,targets,facts=mat
    cfg=late_config()[k];ctx=shape_context(k,weights,z,targets,units,cfg,strict,side)
    parent_net=initial_weights(weights)
    token=k+'-'+str(b);d=folder/arm/token
    spec=dict(registration=key,branch=token,unit='updates' if b else 'transform',codec='zlib',budget=b,start_step=0,stage=k,
       parent=source,seed=seed,inputs=dict(panel=act.summary_tensor(z),target=facts,rule=cfg,source=side,units=units,data=ctx.data),
       initial=parent_net,initial_rng=fingerprint(globals_rng()))
    save(d/'contract.json',spec)
    res=obtain(d,spec,False)
    if not res:
        steps=[];norms=[];probe={};nrows=len(z['head'])
        if ctx.optim:
            def before(opt,args,kwargs):
                probe['gradient']=fingerprint([p.grad for p in opt.param_groups[0]['params']])
            hook=ctx.optim.register_step_pre_hook(before)
        order=np.arange(nrows,dtype='<i8')
        for i in range(b):
            require_strict(torch)
            require(not (folder/'STOP').exists(),'other lane')
            u,loss,norm=ctx.step(i)
            require(np.array_equal(u,order) and math.isfinite(loss) and math.isfinite(norm),'objective exposure')
            if not i:
                hook.remove()
                probe.update(learned=fingerprint(ctx.learned()),adam=fingerprint(ctx.optim.state_dict()))
            steps.append(dict(step=i+1,range=[0,nrows],loss=loss,norm=norm,learned=fingerprint(ctx.learned()),moments=fingerprint(ctx.optim.state_dict())))
            norms.append((loss,norm))
        actor=ctx.materialize()
        require(next(actor.parameters()).is_cuda and all(torch.isfinite(v).all() for v in actor.parameters()),'invalid fitted net')
        adam=ctx.optim.state_dict() if b else {}
        require(not b or bool(adam['state']) and all(int(v['step'])==b and v['exp_avg'].is_cuda and torch.isfinite(v['exp_avg_sq']).all()for v in adam['state'].values()),'steps')
        st=dict(net=tensor_tree(actor.state_dict()),adam=tensor_tree(adam),rng=globals_rng(),history=dict(nonzero=sum(int(n>0) for l,n in norms)),
                learned=tensor_tree(ctx.learned()) if b else {},queue=dict(i=b,size=nrows),counters=dict(updates=b,draws=b*nrows))
        if k in ('A47','S47'):delta=check_delta(weights,st['net'],cfg['columns'])
        else:
            delta=check_delta(weights,st['net'],list(range(615,623)))
            change=weights['head.0.weight']!=st['net']['head.0.weight']
            change[slots(units)]=False;require(not change.any(),'slot leakage')
        draws=sha(order.tobytes()*b);metrics=sha(np.asarray(norms,dtype='<f8').tobytes())
        info=dict(nonzero=st['history']['nonzero'],probe=probe,delta=delta,draws=draws,metrics=metrics,rows=nrows,summary=ctx.data)
        res=commit(d,spec,st,tape_text(steps) if steps else pack(dict(synthesis=ctx.data)),info)
    if arm not in ('hist','control'):wait_peer(folder,arm,token,receipt(res[0]))
    require(res[1]['counters']['updates']==b and res[1]['queue']['i']==b,'units')
    return res,{str(b):dict(proof=receipt(res[0]),end=res[0]['end'],**res[3])}
def train_arrays(k,arm,own=False):
    if k=='W48':
        z,t,m=canonical('W48',arm)
        return z,None,m
    return canonical_targets(('continuations' if own else 'W48') if k=='N49' else k,arm)
def ref_shape(k):
    setup();t='W48' if k=='N49' else k
    b,=schedule()[k]['thresholds']
    root=X/'checks/shapes'/digest(Path(__file__))[:10]/k
    facts=[encroot(t,True)/'verified.json',profile_base(t,True)/'verified.json']
    if k!='W48':facts.append(fork_root(t,True)/'verified.json')
    old=history_parent(PREV[k])
    key=pin(root,dict(key=k,source=old[0],archive=digest(A/'seal.json'),device=profile(torch),rule=schedule()[k]),
                   SHAPECODE+facts+[history_config(k),history_config(k).parent/'closed.json'])
    mat=train_arrays(k,'hist')
    result,rep=carry_shape(root,'hist',k,key,old,mat,schedule()[k],late_config()['T46']['units'])
    ref=hpoint(k,b);original,_=strict_ref(k,b);a=result[1]
    matches=dict(weights=initial_weights(original['net'])==result[0]['weights'],adam=fingerprint(original['adam'])==fingerprint(a['adam']),
              learned=fingerprint(original['learned'])==fingerprint(a['learned']),draws=result[3]['draws']==ref['files']['draws.bin'],
              metrics=result[3]['metrics']==ref['files']['metrics.bin'])
    proof=dict(registration=key,exact=matches,delta=tensor_diff(a['net'],original['net']),historical=tensor_diff(a['net'],archival(k)),report=rep)
    save(root/'comparison.json',proof)
    print(k,matches,proof['delta'],name(root),flush=True)
    require(all(matches.values()),'numerical fit')
    save(root/'verified.json',proof)
def shape_register(k):
    source='W48' if k=='N49' else k
    spec=dict(key=k,actor=PREV[k],parent=pair_input(pathspec(PREV[k])),first=pair_input(pathspec('T46')),
              maps=read(LAYOUT/'verified.json')['raw'],source=source,rule=schedule()[k],panel=read(encroot(source,False)/'verified.json')['raw'])
    if k!='W48':spec['fork']=read(fork_root(source,False)/'verified.json')['raw']
    return paired_register(WAY/k,spec,SHAPECODE+raw_inputs())
def new_shape(k,arm):
    setup();base=WAY/k;reg,spec=registered_spec(base)
    t=spec['source'];parent=pathspec(PREV[k]);token=k+'-'+str(spec['rule']['thresholds'][0])
    extra=[] if k=='W48' else fork_files(t,arm)
    opened=own_input(base,arm,[*raw_inputs(),*layout_files(arm),*plan_input(),*tail_inputs(),*peer_inputs(base,[token,'score']),
                       *packed_parent(parent,arm),*unit_files(arm),*view_files(t,arm),*re_files(t,arm),*extra])
    require(spec['key']==k and spec['rule']==schedule()[k] and spec['panel']==bundle(encroot(t,False),arm)[1]['raw'],'register')
    if k!='W48':require(spec['fork']==bundle(fork_root(t,False),arm)[1]['raw'],'targets')
    require(spec['maps']==bundle(LAYOUT,arm)[1]['raw'] and spec['first']==receipt(source_receipt(pathspec('T46'),arm)[0]),'assignment')
    origin=source_receipt(parent,arm)
    require(receipt(origin[0])==spec['parent'],'parent')
    res,report=carry_shape(base,arm,k,reg,origin,train_arrays(k,arm),spec['rule'],own_units(arm))
    local_assess(base,arm,k,res,reg,report,opened)
if __name__=='__main__':
    labels,mode=sys.argv[1:3]
    for k in labels.split(','):
        require(k in ('A47','S47','W48','N49'),'phase')
        if mode=='control':ref_shape(k)
        elif mode=='run':shape_register(k);run_pair(Path(__file__),WAY/k,[k]);compare_late(k)
        else:new_shape(k,mode)
