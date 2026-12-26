from roads112 import *
import choices112,duplicates112
ROAD_CODE=ROAD_CODE+hash_code('choices','duplicates')
B12_INPUT=(X/'early','B12','commands',8192)
def roads_tag(kind):
    return ROAD/kind
def r2_origin():
    return verified_transfer(HEAD,FAM+'-r2',720896)
def initial_road_inputs(kind,arm):
    lst=[*raw_inputs(),*layout_files(arm),*parent_files(X/'early',arm,'B12')]
    if kind=='decision':lst.extend([*decision_files(arm),*packed_parent(r2_origin(),arm)])
    if kind=='endpoint':lst.extend(layout_files(arm,ROAD/'parent-bank'))
    return lst
def register_inputs(kind):
    root=ROAD/(kind+'-bank')
    states=[early_source(arm)[0] for arm in ('A','B')];require(states[0]==states[1],'initial')
    plan=dict(kind=kind,teacher=states[0],layout=read(LAYOUT/'verified.json')['raw'],
              control=read(X/'checks'/('roads-'+digest(X/'roads112.py')[:10]+'.json')))
    if kind=='decision':
        require(dict(cutoffs())[FAM+'-r2']==720896,'recorded cutoff')
        plan.update(source=read(PACKED/'verified.json')['detail']['data'],r2=pair_input(r2_origin()),seed=103222,widths=[6,18],repeats=4)
    if kind=='endpoint':
        plan.update(parent=read(ROAD/'parent-bank/verified.json')['raw'],rule='d2 >= .8 and d2 minus native >= .35 both directions')
    if kind!='parent':
        plan['gate_control']=read(X/'checks/roads-gates'/kind/digest(X/'roads112.py')[:10]/'verified.json')
    paired_register(root,plan,[*ROAD_CODE,Path(__file__),*raw_inputs()])
def build_input(kind,arm):
    root=ROAD/(kind+'-bank');setup();reg,plan=registered_spec(root)
    opened=own_input(root,arm,[*initial_road_inputs(kind,arm),*peer_inputs(root,['complete'])])
    parent,state=early_source(arm)
    maps,r=bundle(LAYOUT,arm)
    require(r['raw']==plan['layout'] and parent==plan['teacher'],'layout')
    family=maps['family']
    t=mknet(state['net'])
    if kind=='parent':
        add=parents(family)
        lev=newlevels(t.cuda(),add['selected'],rows_of(family))
        add['initial']=lev
        stats=dict(rows=len(lev['tape']),width=add['width'],wins=lev['wins'],first=lev['by_level'],gate=add['width']==12)
    elif kind=='endpoint':
        selection,s=bundle(ROAD/'parent-bank',arm)
        require(s['raw']==plan['parent'],'parent decisions')
        add=endpairs(family,selection['selected'])
        stats,tape=endpoint_gate(t,add,native_input(family['native']),selection['initial']['tape'])
        add['gate_tape']=tape
        dup=duplicates112.audit(rows_of({**maps['base'],**family}),rows_of(add['bank']),add['parents'],add['witness'],{})
        stats.update(aliases=len(dup['pairs']),changed_metadata=len(dup['metadata']))
        add['alias_proof']=dup
    else:
        selected=small_bank(arm);m,_,tape,_=source_receipt(r2_origin(),arm)
        require(digest(PACKED/arm/'selected.z')==plan['source'] and receipt(m)==plan['r2'],'decision sources')
        prereq=choice_set(family,selected['goals'],tape,6)
        items=choice_set(family,selected['goals'],tape,18)
        require(len(prereq)==120 and len({c['id'] for _,c in items})==len(items),'available starts')
        stats,pilot=decision_gate(t,prereq)
        comparison=choices112.split_choices(pilot)
        require(stats['gate']==comparison['combined'],'gate check')
        stats.update(split=comparison['groups'],native_only=comparison['native_only'],no_native_loss=comparison['no_native_loss'])
        stats['cases']=len(items)
        add=dict(cases=[c for _,c in items],rows={c['id']:row for row,c in items},pilot=pilot,split=comparison)
    save(root/arm/'read-set.json',sorted(opened))
    close(root,arm,reg,add,stats)
    require(stats['gate'],'document failed historical entry premise before proceeding')
def issue(kind):
    root=roads_tag(kind)
    init=read(ROAD/(kind+'-bank')/'verified.json')
    require(init['detail']['gate'],'premise')
    cfg=program(kind)
    plan=dict(kind=kind,start=early_source('A')[0],material=init,layout=read(LAYOUT/'verified.json')['raw'],
        order=list(cfg),registered=cfg,seed=95002,segments='complete groups, physical commands include every prefilled move',
        decision='categorical or 8 actions repeated four times, 4 shuffle epochs, 4 starts per update. Effective weights and advantages recorded per ride.')
    paired_register(root,plan,[*ROAD_CODE,Path(__file__),*raw_inputs(),X/'resolved.json'])
def decision_step(ns,add,l,enum):
    table={z['id']:z for z in add['cases']}
    @torch.no_grad()
    def collect(model,row,n):
        require(n==32 and model is l,'panel')
        seed=l.rng.getrandbits(52)
        case=table[row['task_id']]
        paths,records=ns['panel'](model.net,row,case,seed,enum,'cuda')
        old=torch.tensor([paths[0].old],device='cuda')
        actions=torch.tensor([[p.action for p in paths]],device='cuda')
        rewards=old.new_tensor([[p.reward for p in paths]])
        w=8*old.gather(1,actions).exp() if enum else torch.ones_like(rewards)
        w=w/w.sum(1,keepdim=True);shifted=rewards-rewards[:,:1]
        centered=shifted-(w*shifted).sum(1,keepdim=True)
        adv=centered/((w*centered.square()).sum(1,keepdim=True).sqrt()+1.e-4)
        for rec,p,m,v in zip(records,paths,w[0].tolist(),adv[0].tolist(),strict=True):
            rec['decision']=dict(action=p.action,at=len(case['prefix']),weight=m,advantage=v,logp=p.old[p.action],seed=seed)
        return paths,records
    return collect
def issue_road(kind,arm):
    setup();root=roads_tag(kind);reg,plan=registered_spec(root)
    source=ROAD/(kind+'-bank')
    keys=[tag(a,c['budget'])+post for a,row in plan['registered'].items() for c in row for post in ('','-select')]
    opened=own_input(root,arm,[*raw_inputs(),*layout_files(arm),*layout_files(arm,source),
                *parent_files(X/'early',arm,'B12'),*peer_inputs(root,keys)])
    before,state=early_source(arm)
    maps,r=bundle(LAYOUT,arm);add,b=bundle(source,arm)
    require(b==plan['material'] and before==plan['start'] and r['raw']==plan['layout'],'material')
    result={}
    for a in plan['order']:
        plans=plan['registered'][a]
        parent=before;c=plans[0];q,rows,ns=roads(kind,c,maps,add)
        l=new_learner(state['net'],c);h={};tape=b'';out=[]
        if kind=='decision':fn=decision_step(ns,add,l,c['course']=='decision-eight');fit=ns['fit']
        else:fn=fast112.Forward(l);fit=fastfit112.Mini(l)
        for i,cfg in enumerate(plans):
            t=tag(a,cfg['budget'])
            levels=None
            if kind=='parent':
                pr=add['initial'] if i==0 else newlevels(l.net,add['selected'],rows)
                levels=pr['first_unfinished']
                dec=save(root/arm/t/'levels.z',zlib.compress(pack(pr),3))
                wait_peer(root,arm,t+'-select',dict(hash=dec))
            open_road(q,cfg,kind,levels)
            active={k:cfg[k] for k in ('budget','method','group','origin','course','seed','starts_per_batch') if k in cfg}
            parent,tape,h=block(root,arm,a,active,reg,parent,l,q,h,rows,tape,fit=fit,collect=fn,
                        options=dict(material=b['raw'],levels=sha(pack(levels))))
            out.append(dict(stage=t,key=parent,commands=l.commands,updates=l.updates,groups=q.i))
        result[a]=out;gc.collect()
    if kind=='endpoint':
        tapes={}
        for a,out in result.items():
            path=root/arm/out[-1]['stage']
            tapes[a]=[json.loads(line) for line in obtain(path,read(path/'contract.json'))[2].splitlines()]
        evidence=duplicates112.audit(rows_of({**maps['base'],**maps['family']}),rows_of(add['bank']),add['parents'],add['witness'],tapes)
        result_evidence=save(root/arm/'aliases.json',evidence)
    else:result_evidence=None
    save(root/arm/'read-set.json',sorted(opened))
    save(root/arm/'done.json',dict(registration=reg,outputs=result,duplicates=result_evidence,commands=sum(r[-1]['commands'] for r in result.values()),updates=sum(r[-1]['updates'] for r in result.values())))
if __name__=='__main__':
    phase,k,op=sys.argv[1:4]
    require(phase in ('issue','build'),'stage')
    if op=='run':
        for kind in k.split(','):
            require(kind in KINDS,'kind')
            if phase=='build':register_inputs(kind);root=ROAD/(kind+'-bank')
            else:issue(kind);root=roads_tag(kind)
            run_pair(Path(__file__),root,[phase,kind])
    elif phase=='build':build_input(k,op)
    else:issue_road(k,op)
