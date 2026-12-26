"""Late-stage contracts. Configuration only. Historical comparison is separate from the independent workers."""
from bends112 import *
import margin112 as mx,activation112 as act,stream112
from unittest.mock import patch
LPLAN=X/'late-plan'
TRACE=e(110)
MREF=F/'turntune48/registration.json'
NET_ORDER=['R39','L38','R40','D43','R43','W44','R44','W45','R45','T46','R46','A47','R47','S47','R48','W48','N49','RN49','U46','E50','M1']
PREV=dict(zip(NET_ORDER,['S38']+NET_ORDER[:-1]))
PREV.update(U46='R48',E50='RN49')
BASECODE=BEND_CODE+mx.MARGIN_CODE+[Path(__file__),*[F/(k+'.py') for k in ('diagonal_restricted','diagonal_projection','service_head_training','service_window_training')],
                             *[TRACE/(k+'110.py') for k in ('online','fit','restricted','early')]]
def cols_for(k,angle=None):
    if k in ('R39','L38','R40'):return None
    if k in ('R43','D43'):return 'diag'
    if k in ('R46','T46'):return 'units'
    if k in ('R44','W44'):return [552+i*7+j for i in range(9) for j in (5,6)]
    if k in ('R45','W45'):return [553+i*7 for i in range(9) if i!=4]
    if k in ('R47','R48'):return list(range(512,544))
    if k=='RN49':return angle if angle is not None else read(MREF)['columns']
    if k=='M1':return [623]
    raise ValueError(k)
def limit_model(net,cols,units=None):
    if cols is None:return
    if cols=='diag':
        ns=dict(torch=torch);registered('diagonal_restricted.py','restrict',ns);ns['restrict'](net)
    elif cols=='units':
        require(len(set(units))==16,'T46 positions')
        ns=dict(torch=torch,UNITS=units);registered('service_head_training.py','limited',ns);ns['limited'](net)
    else:restrict(net,cols)
def check_delta(st,cur,cols,units=None):
    require(set(st)==set(cur),'parameters')
    stats={}
    for k,v in st.items():
        w=cur[k];diff=(w-v)!=0
        if not diff.any():continue
        stats[k]=int(diff.sum())
        if cols is None:continue
        if cols=='diag':require(k.startswith('head.2.') and not diff[:4].any(),'diagonal mutation '+k)
        elif cols=='units':
            require(k in ('head.0.weight','head.0.bias','head.2.weight'),'units '+k)
            if k=='head.2.weight':diff=diff.T
            diff[units]=False;require(not diff.any(),'unit mutation')
        else:
            require(k=='head.0.weight','column mutation '+k)
            diff[:,cols]=False;require(not diff.any(),'masked columns')
    return stats
def history_config(k):return TRACE/'runs'/(k+'-hist')/'registration.json'
def hpoint(k,b):return read(history_config(k).parent/'closed.json')['points'][str(b)]
def export():
    items={};source={}
    for k in NET_ORDER:
        p=history_config(k);d=read(p)
        source[name(p)]=digest(p)
        setupdata=dict(thresholds=d['thresholds'],seed=d['seed'],prior=PREV[k])
        require(d['tag']==k and d['seed']==(95007 if k=='R45' else 95002),'seed '+k)
        if 'configs' in d:
            rawcfg=d['configs'][0]
            require(all(c==dict(rawcfg,budget=b) for c,b in zip(d['configs'],d['thresholds'],strict=True)),'options')
            require(rawcfg['method']=='grpo' and rawcfg['learning_rate']==.000025 and rawcfg['group']==4 and rawcfg['starts_per_batch']==16 and
                    rawcfg['selection_file']=='uniform-diagnostic.json','GRPO contract')
            cfg={field:rawcfg[field] for field in ('method','group','starts_per_batch','learning_rate','course','origin','selection_file','selection_sha')}
            require(cfg['selection_sha']==digest(F/'greedy-retry/decisions/uniform-diagnostic.json') and
                  read(F/'greedy-retry/decisions/uniform-diagnostic.json')['eligible']==[],'uniform')
            setupdata.update(settings=cfg,cols=cols_for(k))
        items[k]=setupdata
    source[name(MREF)]=digest(MREF)
    require(len(set(items['RN49']['cols']))==20 and all(544<=j<615 for j in items['RN49']['cols']),'service columns')
    h=save(LPLAN/'schedule.json',items)
    save(LPLAN/'verified.json',dict(schedule=h,source=source,archive=digest(A/'seal.json'),code=seal_code(BASECODE),layout=read(LAYOUT/'verified.json')['raw']))
    print(name(LPLAN),h)
def schedule():
    require(read(LPLAN/'verified.json')['schedule']==digest(LPLAN/'schedule.json'),'stage settings')
    return read(LPLAN/'schedule.json')
def plan_input():return [LPLAN/'schedule.json',LPLAN/'verified.json']
def late_online(work,arm,k,key,origin,layout,rule,units=None,seed=None):
    start=origin[1]['net'];m=origin[0];prior=m['semantic']
    cfg=dict(rule['settings'],seed=rule['seed'] if seed is None else seed,initial=initial_weights(start))
    require(cfg['initial']==m['weights'],'start')
    q,banks=standard(dict(cfg,course='retry-16-groups'),layout['base'],layout['family'],dict(ids_by_name(layout['retry'])))
    rows=rows_of(banks);set_retry(q,cfg,[]);q.decision=cfg['selection_sha']
    learner=new_learner(start,cfg);limit_model(learner.net,rule['cols'],units)
    require(not learner.optim.state and net_digest(learner.net)==m['weights'] and learner.commands==learner.updates==0,'fresh')
    details=dict(parameter_mask=rule['cols'],units=units,parent=prior,mode='initial weights only, fresh Adam; empty uniform eligibility')
    h={};tape=b'';fn=fast112.Forward(learner);stats={}
    for b in rule['thresholds']:
        cfg2=dict(cfg,budget=b);token=k+'-'+str(b)
        ctx=patch.object(stream112,'wait_peer',lambda *a:None) if arm=='hist' else contextlib.nullcontext()
        with ctx:
            prior,tape,h=block(work,arm,k,cfg2,key,prior,learner,q,h,rows,tape,options=details,fit=NS['fit_pooled'],collect=fn)
        folder=work/arm/token
        res=obtain(folder,read(folder/'contract.json'));m,st=res[:2]
        require(prior==m['semantic'] and learner.updates==q.i*2 and res[2]==tape,'GRPO counters')
        stats[str(b)]=dict(proof=receipt(m),end=m['end'],delta=check_delta(start,st['net'],rule['cols'],units),steps=res[3]['stats'])
    return res,stats
def history_parent(k):
    st=archival(k)
    return dict(semantic='frozen-'+digest(checked_index()[k]),weights=initial_weights(st)),dict(net=st)
def check_history(k,res,draws=None):
    m,st,tape,info=res;b=m['identity']['budget'];ref=hpoint(k,b)
    parts={field:m['parts'][field]==ref['parts'][field] for field in ('net','adam')}
    require(parts['net'] and parts['adam'],'net or optimizer mismatch '+k+' '+str(parts))
    if 'end' in ref:require(all(st['counters'][field]==v for field,v in ref['end'].items()),'end '+k)
    if draws is not None:require(ref['files']['draws.bin']==draws,'indices '+k)
    if b==schedule()[k]['thresholds'][-1]:
        require(initial_weights(archival(k))==m['weights'],'archival weights '+k)
    return dict(history=digest(history_config(k).parent/'closed.json'),states=parts,draws=draws,weights=m['weights'])
def control_online(k):
    setup();spec=schedule()[k]
    root=X/'checks/late-online'/digest(Path(__file__))[:10]/k
    donor=history_parent(PREV[k])
    units=read(F/'turn-start45/registration.json')['units'] if k=='R46' else None
    layout,rec=bundle(LAYOUT,'A')
    key=pin(root,dict(stage=k,rule=spec,units=units,control=True,archive=digest(A/'seal.json'),profile=profile(torch),
                      parent=donor[0],tasks=rec['raw']),BASECODE+plan_input()+[history_config(k)])
    res,track=late_online(root,'hist',k,key,donor,layout,spec,units)
    points={}
    for b in spec['thresholds']:
        name_=k+'-'+str(b);d=root/'hist'/name_
        points[str(b)]=check_history(k,obtain(d,read(d/'contract.json')))
    save(root/'verified.json',dict(registration=key,points=points,track=track));print(name(root),'exact',spec['thresholds'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='export':export()
    else:
        for k in sys.argv[1].split(','):control_online(k)
