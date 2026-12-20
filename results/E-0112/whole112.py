"""M-02. Frozen U46 and RN49. Vary only the phase gate, then the training rows used in the one-direction ridge fit."""
from end112 import *
import handoff112 as hand, classes112 as service_metrics
from origin112 import evaluate
M2=X/'checks/service-handoff'/digest(Path(__file__))[:10]
TREAT=('start','same_all','fit_all')
def sign():
    setup()
    parents={k:history_parent(k)[0]for k in ('R48','RN49','U46','E50','M1')}
    x=profile_base('E50',True)
    options=dict(device=profile(torch),archive=digest(A/'seal.json'),inputs=parents,phase='M-02 controls only',
        experiment='one gated neuron on first positions vs same vector on all vs same single-direction fit over all distinct prefixes. Fixed 768 IDs, train only.',
        selection='all three, no ranking or feedback',units=late_config()['T46']['units'],directions=[1,3],east=end_settings(),
        budget=schedule()['M1'],calibration=digest(x/'verified.json'),common=digest(e(111)/'service/archive/verified.json'),
        sources=read(LAYOUT/'verified.json')['raw'])
    sources=[*END_CODE,X/'origin112.py',Path(__file__),Path(hand.__file__),Path(service_metrics.__file__),service_metrics.CLASSES,
             x/'verified.json',e(111)/'service/archive/selected.json',F/'service-skills-v1/train.json',*tail_inputs(),*plan_input()]
    for k in parents:sources.extend([checked_index()[k],checked_index()[k].parent/'dev/rides.json'])
    return pin(M2,options,sources),options
@torch.no_grad()
def transfer(variant,reg,opts,z,stats,recipe,baseline,effect):
    parent=archival('RN49');u46=archival('U46')
    start=act.cuda_policy(baseline)
    buf=act.cuda_policy(parent)
    teacher=act.cuda_policy(u46)
    x=z['head'].cuda();tag=z['index'].cuda();first=z['step'].cuda()==0
    use=(tag%5)!=0
    require(int(use[first].sum())==768 and int(first.sum())==960 and stats['parent']==initial_weights(parent),'training panel')
    col=effect['columns'];slot=effect['unit'];hidden=start.head[0]
    require(hidden.weight[slot,623]>0 and hidden.bias[slot]==-hidden.weight[slot,623],'initial gate')
    base_scores=start.head(x)
    input_q=buf.head(x);u=teacher.head(x)
    selected=use&first if variant!='fit_all' else use
    if variant!='start':
        hidden.weight[slot,623]=0;hidden.bias[slot]=0
    if variant=='fit_all':
        axis=act.east_api()
        theta=axis.contrasts(axis.ridge(x[selected][:,col],axis.center(u[selected]-input_q[selected])))
        require(tuple(theta.shape)==(71,4) and len(torch.unique(tag[selected]))==768,'fit')
        hidden.weight[slot,col]=theta[:,1]
    result=start.head(x)
    change=result.argmax(1)!=input_q.argmax(1)
    against_start=result.argmax(1)!=base_scores.argmax(1)
    raw=hidden(x)[:,slot].relu()
    report=dict(method=variant,spare=recipe['spare'],rows=int(selected.sum()),names=int(torch.unique(tag[selected]).numel()),
           maps=sha(pack(tag[selected].tolist())),fitted=fingerprint(hidden.weight[slot,col]),slot=slot,
           first=int(change[first].sum()),later=int(change[~first].sum()),active_later=int((raw[~first]>0).sum()),
           vs_start_first=int(against_start[first].sum()),vs_start_later=int(against_start[~first].sum()),
           teacher_matches=int((result.argmax(1)==u.argmax(1)).sum()),initial_matches=int((input_q.argmax(1)==u.argmax(1)).sum()))
    after=tensor_tree(start.state_dict())
    if variant=='start':
        require(initial_weights(after)==initial_weights(baseline) and not report['later'] and not report['active_later'],'anchor')
    else:
        changes={k:torch.nonzero(t!=after[k]) for k,t in baseline.items() if not torch.equal(t,after[k])}
        allow=set(col+[623])if variant=='fit_all' else {623}
        require(set(changes)=={'head.0.weight','head.0.bias'} and changes['head.0.bias'].flatten().tolist()==[slot]
                and all(i==slot and j in allow for i,j in changes['head.0.weight'].tolist()),'perturbation bounds')
    cfg=dict(registration=reg,branch='E50-0',seed=95002,stage='E50',parent=opts['inputs']['RN49']['semantic'],
             teacher=opts['inputs']['U46']['semantic'],unit='transform',budget=0,codec='zlib',variant=variant,source=stats['tape'])
    st=dict(net=after,adam={},rng=globals_rng(),history=dict(take=recipe,teacher=opts['inputs']['U46']['semantic'],coef=hidden.weight[slot,col].cpu().tolist()),
            queue=dict(i=0,positions=len(x)),counters=dict(updates=0,draws=report['rows']))
    save(M2/variant/'transform.json',cfg)
    folder=M2/variant/'hist/E50-0';res=obtain(folder,cfg,False)
    if res is None:res=commit(folder,cfg,st,pack(report),report)
    require(fingerprint(st)==fingerprint(res[1]) and res[3]==report,'transform validation')
    return res,report
def run(variant):
    require(variant in TREAT,'variant')
    key,opts=sign()
    folder=M2/variant
    layout,rec=bundle(LAYOUT,'A')
    require(rec['raw']==opts['sources'],'allowed task set')
    z,tr,stats=view_data('E50','hist')
    rn,u=archival('RN49'),archival('U46')
    fold=act.adaptive_fold(rn,z,opts['units'],opts['east']['reference_slots'])
    recipe=fold['f']
    require(not recipe['first'] and not recipe['later'],'historical compression')
    baseline,effect=act.apply_east(rn,u,z,recipe)
    require(initial_weights(baseline)==initial_weights(archival('E50')),'registered E50')
    save(folder/'prep.json',dict(fold=fold,baseline=effect))
    setup()
    e50,shift=transfer(variant,key,opts,z,stats,recipe,baseline,effect)
    devs={t:read(checked_index()[t].parent/'dev/rides.json') for t in hand.TAGS}
    e_summary,e_rides=evaluate(folder,'E50',e50)
    m1,tracking=prepared_online(folder,'hist','M1',key,e50,layout,opts['budget'])
    m_summary,m_rides=evaluate(folder,'M1',m1)
    if variant=='start':
        require(initial_weights(archival('M1'))==m1[0]['weights'] and m_rides==devs['M1'] and e_rides==devs['E50'],'M1 reference')
    changes={}
    for k,v in [('E50',e_rides),('M1',m_rides)]:
        changes[k]=compare(devs[k],v)
        devs[k]=v
    risk={k:service_metrics.routes(v,baseline=variant=='start' and k=='M1')for k,v in devs.items()}
    codes=save(folder/'services.json',risk)
    comp=save(folder/'paired.json',changes)
    report=dict(registration=key,variant=variant,synthesis=shift,E50=e_summary,M1=m_summary,GRPO=tracking,service=codes,paired=comp)
    save(folder/'outcomes.json',report)
    print(variant,shift,risk['M1']['counts'],flush=True)
def score_train(variant):
    cpu_only();folder=M2/variant
    outcomes=read(folder/'outcomes.json')
    require(outcomes['registration']==digest(M2/'registration.json'),'plan')
    nets={};devs={}
    for k in hand.TAGS:
        if k in ('E50','M1'):
            path=folder/'hist'/('M1-1024' if k=='M1' else 'E50-0')
            if k=='M1':cfg=read(path/'contract.json')
            else:cfg=read(folder/'transform.json')
            m,st,tape,info=obtain(path,cfg)
            require(receipt(m)==outcomes[k]['receipt'],'weights')
            weights=st['net'];d=folder/k/'dev.json'
            require(digest(d)==outcomes[k]['dev']['tape'],'rides')
        else:weights=archival(k);d=checked_index()[k].parent/'dev/rides.json'
        nets[k]=act.cpu_policy(weights)
        devs[k]=read(d)
    report=hand.analyze(nets,folder/'prefixes',devs,*hand.take())
    if variant=='start':
        require(report==read(X/'handoff/report.json'),'training baseline')
    save(folder/'verified.json',dict(outcomes=digest(folder/'outcomes.json'),prefixes=digest(folder/'prefixes/report.json')))
def final():
    out={}
    for name in TREAT:
        f=M2/name
        ok=read(f/'verified.json')
        require(ok['outcomes']==digest(f/'outcomes.json') and ok['prefixes']==digest(f/'prefixes/report.json'),'results')
        p=read(f/'outcomes.json')
        require(p['service']==digest(f/'services.json') and p['paired']==digest(f/'paired.json'),'losses')
        changes={k:{field:g[field]for field in ('gained','lost','common','identical')}for k,g in read(f/'paired.json').items()}
        out[name]=dict(summary=p['synthesis'],dev={k:v['counts']for k,v in read(f/'services.json').items()},
                    changes=changes,steps=p['M1']['end'],train={k:v['accuracy']for k,v in read(f/'prefixes/report.json')['scores'].items()})
    require(out['start']['summary']['fitted']==out['same_all']['summary']['fitted'],'only gate')
    save(M2/'verified.json',dict(registration=digest(M2/'registration.json'),arms=out))
    print(M2,[out[n]['train']['M1'] for n in TREAT])
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='run':
        for k in TREAT:run(k)
    elif phase=='train':
        for k in TREAT:score_train(k)
        final()
    elif phase=='summary':final()
    else:raise ValueError(phase)
