"""U46. Fresh selected service episodes, historical tensor order and state-consistent full-batch CUDA updates."""
from servicebank112 import *
UCODE=SKILL_CODE+[Path(__file__),F/'service_twotapes48.py']
def teaching_settings():
    p=read(SKILL_RULE)
    require(p['protect']==[10.,80.] and p['lr']==.00025 and p['seed']==95002,'U46 settings')
    return {f:p[f] for f in ('protect','lr','seed')}
@torch.no_grad()
def compile_teacher(weights,rawdata,sample,ref=False):
    net=act.cpu_policy(weights);rows=train_service()
    f=shape_functions(None,'service_twotapes48','rows_of features')
    parts=[];seen={}
    for record_ in sample['selected']:
        i=record_['parent'];row=rows[i]
        require(row['required'] and row['group']<4,'service required')
        conflict,seq,fields=f.rows_of(i,row,record_)
        require(not conflict,'self overlap')
        data=f.features(net,seq,fields)
        for x,a in zip(data['head'],data['action'],strict=True):
            key=x.tobytes();require(seen.setdefault(key,int(a))==int(a),'service feature collision')
        parts.append(data)
    z={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    if ref:
        root=F/'twotapes48';p=read(root/'result.json')
        require(p['data']==digest(root/'views.npz') and p['selected']==digest(root/'selected.json'),'old U46 sources')
        require(read(root/'selected.json')['new']==sample['selected'],'selection')
        with np.load(root/'views.npz',allow_pickle=False) as v:
            take=v['amount']==2
            for key,vals in z.items():require(np.array_equal(v[key][take],vals),'old selection '+key)
    current=dict(head=torch.from_numpy(z['head']),action=torch.from_numpy(z['action']),change=torch.from_numpy(z['change'])>0)
    require(torch.equal(current['action'],rawdata['action']) and torch.equal(current['change'],rawdata['change']),'service decisions')
    shift=float((current['head']-rawdata['head']).abs().max())
    require(torch.allclose(current['head'],rawdata['head'],atol=2e-5,rtol=1e-5),'mixed panel')
    return current,dict(cpu_shift=shift,unique=len(seen),rows=len(z['head']),feature_digest=record(current['head']),
               changed=int(current['change'].sum()),names=sha(pack([q['task']for q in sample['selected']])))
def teach_context(weights,sample,panel,cfg):
    won=panel['won'].bool()
    actor=shape_model(None,weights)
    x=torch.cat([sample['head'],panel['head'][won]]).cuda()
    actions=torch.cat([sample['action'],panel['action'][won]]).cuda()
    change=sample['change'].cuda();n=len(change);q=actor.head(x)
    mismatch=(q.argmax(1)!=actions)
    require(torch.equal(mismatch,torch.cat([change,torch.zeros(int(won.sum()),dtype=torch.bool,device='cuda')])),'U46 supervision')
    gap=shape_functions(None,'service_detour48','gap').gap
    cols=list(range(544,627));lesson=shape_functions(None,'service_skillorder48','params predict loss order',
                                  dict(gap=gap,INPUT=cols,PRESERVE=cfg['protect'],HALF=128))
    require(all(lesson.order('reverse',s)==1 for s in range(128)),'reverse curriculum')
    margin=(gap(q,actions)*.5).clamp(min=.005,max=.05);margin[:n][change]=.025
    u=dict(x=x,a=actions,h=actor.head[0](x),w=actor.head[2].weight,bias=actor.head[2].bias,q=q,local=x[:,cols].contiguous(),target=margin,
           k=n,plain=~change,masks={'all':change},changes=change)
    delta=lesson.params(u,'local').requires_grad_(True)
    optim=torch.optim.Adam([delta],lr=cfg['lr'])
    def materialize():
        out=shape_model(None,weights)
        out.head[0].weight[:,cols]+=delta.detach()
        require(torch.allclose(out.head(x),lesson.predict(u,'local',delta.detach()),atol=2e-5),'U46 effect')
        return out
    def evaluation(net):
        wrong=net.head(x).argmax(1)!=actions
        return dict(first_two_correct=int((change&~wrong[:n]).sum()),both=int((~wrong[:n][change].reshape(-1,2)).all(1).sum()),
            damaged_plain=int((wrong[:n]&~change).sum()),damaged_native=int(wrong[n:].sum()),pred=record(net.head(x).argmax(1)))
    data=dict(margin=record(margin),native=int(won.sum()),pairs=int(change.sum()//2),examples=len(actions),targets=record(actions),protected=record(x[n:]),
              selected_inputs=record(x[:n]),initial=evaluation(actor))
    return SimpleNamespace(optim=optim,loss=lambda:lesson.loss(u,delta,'local'),delta=delta,finish=materialize,measure=evaluation,data=data)
def fit_teacher(root,arm,reg,origin,cfg,steps,sample,training,z,native,scope='matched'):
    seed=cfg['seed'];setup(seed)
    prior=origin[0]['semantic'];weights=origin[1]['net']
    require(initial_weights(weights)==native['parent'],'same actor')
    ctx=teach_context(weights,sample,z,cfg)
    info=dict(cfg=cfg,labels=training,native=native,usage=ctx.data,scope=scope)
    save(root/arm/'U46-inputs.json',info)
    series={};all_metrics=[];counts=[];start=0
    size=ctx.data['examples']
    ids=np.arange(size,dtype='<i8')
    for b in steps:
        token='U46-'+str(b);d=root/arm/token
        spec=dict(registration=reg,branch=token,unit='updates',codec='zlib',budget=b,start_step=start,stage='U46',
            parent=prior,seed=seed,inputs=info,initial=initial_weights(weights),initial_rng=fingerprint(globals_rng()),
            previous=dict(delta=fingerprint(ctx.delta.detach()),optimizer=fingerprint(ctx.optim.state_dict())))
        save(d/'contract.json',spec)
        res=obtain(d,spec,False)
        if res is None:
            rows=[]
            for j in range(start,b):
                require_strict(torch);require(not (root/'STOP').exists(),'peer')
                loss=ctx.loss();ctx.optim.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_([ctx.delta],1.,error_if_nonfinite=True)
                probe=record(ctx.delta.grad)
                ctx.optim.step()
                rows.append(dict(step=j+1,range=[0,size],loss=float(loss.detach()),norm=float(norm),gradient=probe,
                      parameter=record(ctx.delta),adam=fingerprint(ctx.optim.state_dict())))
            trained=ctx.finish()
            st=dict(net=tensor_tree(trained.state_dict()),adam=tensor_tree(ctx.optim.state_dict()),learned=dict(delta=tensor_tree(ctx.delta)),
                  history=dict(metric_prefix=sha(pack(all_metrics)),prior_steps=start),queue=dict(i=b,size=size),
                  rng=globals_rng(),counters=dict(updates=b,draws=b*size))
            verify_off(st)
            details=dict(evaluation=ctx.measure(trained),delta=check_delta(weights,st['net'],list(range(544,627))))
            res=commit(d,spec,st,tape_text(rows),details)
        else:
            st=res[1];verify_off(st)
            require(st['queue']['size']==size and st['history']==dict(metric_prefix=sha(pack(all_metrics)),prior_steps=start),'cursor')
            with torch.no_grad():ctx.delta.copy_(st['learned']['delta'])
            ctx.optim.load_state_dict(st['adam'])
            require(net_digest(ctx.finish())==res[0]['weights'] and fingerprint(ctx.optim.state_dict())==fingerprint(st['adam']),'restore U46')
            apply_rng(st['rng'])
        require(res[0]['weights']==initial_weights(st['net']) and fingerprint(globals_rng())==fingerprint(st['rng']),'roundtrip U46')
        if arm not in ('hist','control'):wait_peer(root,arm,token,receipt(res[0]))
        prior=res[0]['semantic'];start=b
        for line in res[2].splitlines():
            v=json.loads(line);all_metrics.append((v['loss'],v['norm']));counts.append(int(v['norm']>0))
        require(len(all_metrics)==b,'update count')
        series[str(b)]=dict(proof=receipt(res[0]),end=res[0]['end'],nonzero=sum(counts),draws=sha(ids.tobytes()*b),
                  metrics=sha(np.asarray(all_metrics,dtype='<f8').tobytes()),**res[3])
    return res,series
def uref():return X/'checks/teacher-fit'/digest(Path(__file__))[:10]
def control_teacher(limit=None):
    setup();root=uref();rule=schedule()['U46'];actor=history_parent('R48');cfg=teaching_settings()
    reg=pin(root,dict(stage='U46',scope='archived R48 control',rule=rule,config=cfg,device=profile(torch),archive=digest(A/'seal.json')),
      UCODE+[SKILL_RULE,history_config('U46'),history_config('U46').parent/'closed.json',skill_ctrl()/'verified.json',encroot('W48',True)/'verified.json'])
    z,tapes,stats=canonical('W48','hist')
    raw,sample,proof=service_data('R48','hist')
    re,m=compile_teacher(actor[1]['net'],raw,sample,True)
    use=[b for b in rule['thresholds'] if limit is None or b<=limit]
    res,track=fit_teacher(root,'hist',reg,actor,cfg,use,re,m,z,stats)
    out={}
    for b in use:
        ref=hpoint('U46',b);original,_=strict_ref('U46',b)
        d=root/'hist'/('U46-'+str(b));q=obtain(d,read(d/'contract.json'))
        truth=dict(weights=initial_weights(original['net'])==q[0]['weights'],adam=fingerprint(original['adam'])==fingerprint(q[1]['adam']),
                learned=fingerprint(original['learned'])==fingerprint(q[1]['learned']),draws=ref['files']['draws.bin']==track[str(b)]['draws'],
                metrics=ref['files']['metrics.bin']==track[str(b)]['metrics'])
        out[str(b)]=truth
        save(root/(str(b)+'.json'),truth);print('U46',b,truth,q[3],flush=True)
        require(all(truth.values()),'reference replay')
    if limit is None:save(root/'verified.json',dict(registration=reg,proof=out,track=track));print(name(root))
def sign_teacher():
    spec=dict(stage='U46',prior=pair_input(pathspec('R48')),settings=teaching_settings(),rule=schedule()['U46'],
               panel=read(encroot('W48',False)/'verified.json')['raw'],source=read(SERVICE/'verified.json')['raw'],protocol='own eligible masks only. Preserve native victories.')
    return paired_register(WAY/'U46',spec,UCODE+raw_inputs())
def own_teacher(arm):
    setup();root=WAY/'U46';reg,spec=registered_spec(root)
    parent=pathspec('R48');tags=['U46-'+str(n) for n in spec['rule']['thresholds']]+['score']
    opened=own_input(root,arm,[*raw_inputs(),*layout_files(arm),*plan_input(),*peer_inputs(root,tags),*packed_parent(parent,arm),
                  *view_files('W48',arm),*re_files('W48',arm),*layout_files(arm,SERVICE),SERVICE/arm/'double.npz',SKILL_MAPS])
    start=source_receipt(parent,arm)
    require(receipt(start[0])==spec['prior'] and spec['rule']==schedule()['U46'],'parent')
    z,tapes,stats=canonical('W48',arm)
    raw,sample,proof=service_data('R48',arm)
    require(proof['raw']==spec['source'] and bundle(encroot('W48',False),arm)[1]['raw']==spec['panel'],'service receipts')
    require(proof['detail']['actor']==initial_weights(start[1]['net']),'service actor')
    re,m=compile_teacher(start[1]['net'],raw,sample)
    res,track=fit_teacher(root,arm,reg,start,spec['settings'],spec['rule']['thresholds'],re,m,z,stats)
    local_assess(root,arm,'U46',res,reg,track,opened)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='control':control_teacher()
    elif mode=='cut':control_teacher(64)
    elif mode=='run':sign_teacher();run_pair(Path(__file__),WAY/'U46',[])
    else:own_teacher(mode)
