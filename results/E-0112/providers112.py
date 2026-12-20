"""Last 16 source streams, including ancestors of X32, from side-specific preparations only."""
from mixed112 import *
import drive_outlets112
PROVIDERS=X/'providers'
NATIVE_ONLY='own-native-more'
X23='goal-count-all-extra'
PREP={**MCP,**{v:W_BUDGET for v in ['elite-cold',*ADDED]},
      **{'goal-count-'+k:[12288,16384] for k in XS},NATIVE_ONLY:[12288],**{v:[32,128,512,2048] for v in ROLLOUT}}
P_CODE=MCODE+[Path(__file__),Path(drive_outlets112.__file__),*[F/(k+'.py') for k in ('elite_initializer','achieved_elite','own_grpo_transfer','leader_transfer','mean_transfer')]]
def last():return {a:v for a,v in classes().items() if v[0]['origin'] in (*MIX,*PREP)}
def provider_proof():return X/'checks'/('providers-'+digest(Path(__file__))[:10]+'.json')
def upstream(key):
    if key=='elite-cold':return None
    if key in ADDED or key in ROLLOUT:return PARENT25
    if key in MCP:return X/'early','B12','commands',8192
    return w_parent('A11')
def prep_bank(key):
    if key in MCP:return [MC]
    if key in ROLLOUT:return [VALUES]
    if key in ADDED:return [PACKED,stage_location('size',False)]
    if key.startswith('goal-count-'):return [PACKED,stage_location('goals',False)]
    return [PACKED]
def prep_files(key,arm):
    if key in MCP:return [*layout_files(arm,MC),*(MC/arm/'part').glob('*.npz')]
    if key in ROLLOUT:return [*layout_files(arm,VALUES),VALUES/arm/'train.npz']
    if key.startswith('goal-count-'):return data_files(arm,'A11')+extra_files('goals',arm)
    return data_files(arm,'W1')+(extra_files('size',arm) if key in ADDED else [])
def prep_dataset(key,arm):
    if key in MCP:return Returns(key,arm)
    if key in ROLLOUT:return PolicyImprovement(key,arm)
    native=now_bank(arm,'native')
    if key in ADDED:return MoreData(key,native,index_source('size',arm))
    if key.startswith('goal-count-'):return MoreData(key.removeprefix('goal-count-'),native,index_source('goals',arm),now_bank(arm,'goal'))
    return Batch(native)
def prep_point(key,b):return key+'-'+str(b)
def anchor(key,arm):
    p=upstream(key)
    if p is None:return None,None
    if key in MCP:
        m,st=early_source(arm)
        return dict(key=m,weights=initial_weights(st['net']),state=fingerprint(st)),st
    m,st=source_receipt(p,arm)[:2]
    return receipt(m),st
def plan_prep(key):
    root=OFFSHOOT/key
    u,v=[anchor(key,s)[0] for s in ('A','B')];require(u==v,'preparation initial')
    spec=dict(stage=key,inputs={name(p):read(p/'verified.json')['raw'] for p in prep_bank(key)},initial=u,
         start='random' if u is None else 'W8192 complete' if key.startswith('goal-count-') or key==NATIVE_ONLY else 'only tensors',
         rate=.000025 if key in ROLLOUT else .0001,sites=PREP[key],seed=95002,rng2=95003 if key in MCP else None,
         clip=1.,batch=64 if key in ROLLOUT else 96,dev=[16384] if key==X23 else [])
    paired_register(root,spec,[*P_CODE,provider_proof(),*raw_inputs()])
def prepare_one(key,arm):
    setup();root=OFFSHOOT/key;reg,spec=registered_spec(root)
    p=upstream(key)
    tags=[prep_point(key,b) for b in spec['sites']]+[prep_point(key,b)+'-dev' for b in spec['dev']]
    sources=packed_parent(p,arm) if p else []
    opened=own_input(root,arm,[*prep_files(key,arm),*sources,*raw_inputs(),*peer_inputs(root,tags)])
    u,st=anchor(key,arm);require(u==spec['initial'],'upstream')
    require(spec['inputs']=={name(p):bundle(p,arm)[1]['raw'] for p in prep_bank(key)},'prepared bytes')
    net=st['net'] if st else None
    l=ReturnFit(net) if key in MCP else Fitting(net,rate=spec['rate'])
    if spec['start']=='W8192 complete':
        verify_off(st);l.restore(st)
        require(l.step==8192,'cutover')
    else:require(not l.optim.state and not l.step,'fresh')
    if u:require(net_digest(l.net)==u['weights'],'loaded net')
    parent=u['key'] if u else 'RANDOM-95002'
    d=prep_dataset(key,arm)
    summary={}
    for b in spec['sites']:
        title=prep_point(key,b)
        m,st,_,stats=advance_fit(d,root/arm,title,key,reg,parent,l,b,stop=root/'STOP')
        wait_peer(root,arm,title,receipt(m))
        parent=m['semantic']
        check=assess(root,arm,title,l) if b in spec['dev'] else None
        require(fingerprint(l.state())==fingerprint(st) and stats['draws']==b*spec['batch'],'count')
        summary[title]=dict(key=parent,stats=stats,dev=check)
    save(root/arm/'read-set.json',sorted(opened))
    save(root/arm/'done.json',dict(registration=reg,label=key,last=parent,records=summary))
def parent_point(key):
    root=OFFSHOOT/key
    if key in MIX:return root,key,'transform',0
    n=PREP[key][-1]
    return root,prep_point(key,n),'updates',n
def before16(maps,c):
    if c['group']==32:
        require(c['course']=='leader-transfer','leader type')
        return Schedule(maps['base'],c['seed']),rows_of(maps['base'])
    q,rows=standard(dict(c,course='retry-16-groups'),maps['base'],maps['family'],dict(ids_by_name(maps['retry'])))
    return q,rows_of(rows)
def historical16():
    cpu_only()
    maps,_=ingredients('rates');results={}
    origins=read(X/'resolved.json')['origins']
    for kind in ('rates','peak','suffix','rollouts','leaders'):drive_outlets112.checked(kind)
    require(len(last())==16 and {v[0]['origin'] for v in last().values()}==set(MIX)|set(PREP),'expected streams')
    for a,cfgs in last().items():
        c=cfgs[0];k=c['origin']
        f=D/origins[k][0] if k!=X23 else F/'achieved-goal-diversity/all-extra/models/warm/16384/weights.pt'
        require(digest(f)==c.get('source_weights',c.get('parent_weights')),str(f))
        q,rows=before16(maps,c)
        it=historical_tape(a,cfgs[-1]['budget'])
        total=0;points=[]
        for cfg in cfgs:
            if c['group']==4:set_retry(q,cfg,[])
            while total<cfg['budget']:
                row=next(it);check_issue(q,row,cfg,'other')
                require(row['group']==q.i and row['task'] in rows,'ordering')
                total=row['commands']
            points.append(dict(bound=cfg['budget'],actual=total,draws=q.i,state=fingerprint(qstate(q))))
        results[a]=dict(parent=name(f),sha=digest(f),thresholds=points)
    save(provider_proof(),results)
    print(name(provider_proof()),len(results),sum(x['thresholds'][-1]['draws'] for x in results.values()))
def for_one(key):
    chosen={a:v for a,v in last().items() if v[0]['origin']==key}
    require(chosen and all(a in read(provider_proof()) for a in chosen),'validated schedule')
    return chosen
def plan_branch(key):
    root=PROVIDERS/key
    spec=dict(initial=pair_input(parent_point(key)),program=for_one(key),layout=read(LAYOUT/'verified.json')['raw'],stage=key,
           dev=[65536] if key==X23 else [],restart='fresh Adam')
    paired_register(root,spec,[*P_CODE,provider_proof(),*raw_inputs(),X/'resolved.json'])
def run_branch(key,arm):
    setup();root=PROVIDERS/key;reg,spec=registered_spec(root)
    tags=[tag(a,c['budget'])+post for a,v in spec['program'].items() for c in v for post in ('','-dev')]
    opened=own_input(root,arm,[*raw_inputs(),*packed_parent(parent_point(key),arm),*layout_files(arm),*peer_inputs(root,tags)])
    m,st=source_receipt(parent_point(key),arm)[:2];layout,meta=bundle(LAYOUT,arm)
    require(receipt(m)==spec['initial'] and spec['layout']==meta['raw'],'initial mismatch')
    summary={}
    for a,cs in sorted(spec['program'].items()):
        if cs[0]['group']==4:
            summary[a]=retry_transfer(root,reg,arm,a,cs,(m,st),layout,spec['dev'])
        else:
            require(len(cs)==1,'leader')
            c=dict(cs[0]);c.pop('parent_weights');c['initial_tensors']=m['weights']
            q,rows=before16(layout,c);l=new_learner(st['net'],c)
            before,tape,h=block(root,arm,a,c,reg,m['semantic'],l,q,{},rows,b'',fit=fast(l,c) or objectives.fit,collect=fast112.Forward(l))
            summary[a]={tag(a,c['budget']):dict(semantic=before,weights=net_digest(l.net),commands=l.commands,updates=l.updates,groups=q.i)}
        gc.collect()
    save(root/arm/'read-set.json',sorted(opened))
    save(root/arm/'done.json',dict(registration=reg,outputs=summary))
if __name__=='__main__':
    phase_mode=sys.argv[1]
    if phase_mode=='control':historical16()
    else:
        require(phase_mode in ('build','issue'),'mode')
        for k in sys.argv[2].split(','):
            if sys.argv[3]=='run':
                if phase_mode=='build':plan_prep(k);folder=OFFSHOOT
                else:plan_branch(k);folder=PROVIDERS
                run_pair(Path(__file__),folder/k,[phase_mode,k])
            else:(prepare_one if phase_mode=='build' else run_branch)(k,sys.argv[3])
