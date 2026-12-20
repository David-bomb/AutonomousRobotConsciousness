from matched112 import *
def matched_plan(kind):
    root=MATCH/(kind+'-bank')
    suffix='-archive' if kind=='detour' else '-own'
    proof=X/'checks/matched'/kind/(digest(X/'matched112.py')[:10]+suffix)/'verified.json'
    plan=dict(kind=kind,layout=read(LAYOUT/'verified.json')['raw'],hist=digest(proof),configs=screening(kind),
        declared='Fixed historical arms and mixtures. No external pilot read, recomputed or assumed passed.',
        origin=read(PAIRS/'first/verified.json')['result'] if kind!='detour' else 'geometry',
        archive256=read(REFRESH/'verified.json')['raw'] if kind=='service' else None)
    paired_register(root,plan,[*C_MATCH,Path(__file__),X/'resolved.json',proof])
def actual_matched(kind,arm):
    setup();root=MATCH/(kind+'-bank')
    reg,plan=registered_spec(root)
    files=layout_files(arm)
    if kind!='detour':files+=teacher_files(PAIRS/'first',arm)
    if kind=='service':files+=layout_files(arm,REFRESH)
    opened=own_input(root,arm,[*files,*peer_inputs(root,['complete'])])
    require(bundle(LAYOUT,arm)[1]['raw']==plan['layout'],'material')
    if kind!='detour':require(own_teacher('first',arm)[1]['result']==plan['origin'],'training teacher')
    if kind=='service':require(bundle(REFRESH,arm)[1]['raw']==plan['archive256'],'native inventory')
    data,report=build_matched(kind,arm,root/arm,True)
    save(root/arm/'read-set.json',sorted(opened))
    close(root,arm,reg,data,report)
    require(report['training_support'],'small paired training bank')
def setup_learning(kind):
    root=MATCH/kind
    source=read(MATCH/(kind+'-bank')/'verified.json')
    require(source['detail']['training_support'],'premise')
    paired_register(root,dict(kind=kind,schedules=schedules(kind),order=list(schedules(kind)),origin=pair_input(transfer_input('A11')),
                layout=read(LAYOUT/'verified.json')['raw'],material=source,mixtures=screening(kind),
                protocol='Fixed chosen configurations including mixture schedule. Actual native sources, fresh Adam, 16 pooled starts.'),
        [*C_MATCH,Path(__file__),X/'resolved.json',*raw_inputs()])
def study(kind,arm):
    setup();root=MATCH/kind;upstream=MATCH/(kind+'-bank')
    reg,plan=registered_spec(root)
    titles=[tag(a,c['budget']) for a,items in plan['schedules'].items() for c in items]
    inp=transfer_input('A11')
    opened=own_input(root,arm,[*layout_files(arm),*layout_files(arm,upstream),*raw_inputs(),*packed_parent(inp,arm),*peer_inputs(root,titles)])
    m,st=source_receipt(inp,arm)[:2]
    base,info=bundle(LAYOUT,arm);add,r=bundle(upstream,arm)
    require(receipt(m)==plan['origin'] and r==plan['material'] and info['raw']==plan['layout'],'dependency')
    result={}
    for a in plan['order']:
        ls=plan['schedules'][a];cfg=ls[0];seed=cfg['seed']
        q,pools=make_queue(kind,add,base,cfg,True)
        rows=rows_of(pools);scratch=cfg['origin']=='scratch'
        l=new_learner(None if scratch else st['net'],cfg)
        parent='RANDOM-'+str(seed) if scratch else m['semantic']
        tape=b'';h={};out=[];fn=fast112.Forward(l)
        for j,c in enumerate(ls):
            q.begin_block(c)
            active={k:v for k,v in c.items() if k not in ('source_weights','family_bank',TOKENS[kind])}
            require(c['group']==4 and c['starts_per_batch']==16 and c['learning_rate']==.000025,'registered GRPO')
            parent,tape,h=block(root,arm,a,active,reg,parent,l,q,h,rows,tape,fit=NS['fit_pooled'],collect=fn,
                         options=dict(bank=r['raw'],mixture=plan['mixtures'][a][j],identity=net_digest(l.net)))
            require(l.updates==q.i*2,'updates')
            out.append(dict(stage=tag(a,c['budget']),key=parent,commands=l.commands,updates=l.updates,groups=q.i))
            if j==0 and arm=='B':
                # New instances are restored only from the verified first generation of B.
                t=out[-1]['stage'];f=root/arm/t
                stored=obtain(f,read(f/'contract.json'))[1]
                q,_=make_queue(kind,add,base,cfg,True)
                l=new_learner(None,cfg)
                h=install(l,q,stored);fn=fast112.Forward(l)
        result[a]=out;gc.collect()
    save(root/arm/'read-set.json',sorted(opened))
    save(root/arm/'done.json',dict(registration=reg,outputs=result,commands=sum(r[-1]['commands'] for r in result.values()),updates=sum(r[-1]['updates'] for r in result.values())))
if __name__=='__main__':
    phase,k,op=sys.argv[1:4];require(phase in ('issue','build'),'stage')
    if op=='run':
        for kind in k.split(','):
            require(kind in TRACK,'kind')
            if phase=='build':matched_plan(kind);root=MATCH/(kind+'-bank')
            else:setup_learning(kind);root=MATCH/kind
            run_pair(Path(__file__),root,[phase,kind])
    elif phase=='build':actual_matched(k,op)
    else:study(k,op)
