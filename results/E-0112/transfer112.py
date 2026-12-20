from cross112 import *
ON=X/'online'
ACTIVE_CODE=BASELINE_CODE+[Path(__file__),X/'cross112.py',X/'fastfit112.py',X/'retry112.py',X/'fast112.py']
def rx_parent(label):
    require(label in TREAT,'cross condition')
    step=8192 if label.startswith('W') else 24576
    return (TX[label],tagfit(label,step),'updates',step)
def src(a):
    return blocks(read(X/'resolved.json')['registrations'][a])
def cross_inputs(label):
    title=R28 if label.startswith('W') else R34
    programs=src(title)
    if '0' in label:programs=[c for c in programs if c['budget']<=65536]
    return title,programs
def source_receipt(info,arm):
    return fetch(info[0],arm,*info[1:])
def pair_input(info):
    a,b=[receipt(source_receipt(info,arm)[0]) for arm in ('A','B')]
    require(a==b,'not paired')
    return a
def packed_parent(info,arm):
    return parent_files(info[0],arm,info[1])
def verified_transfer(root,a,n):
    return root,tag(a,n),'groups',n
def transfer_input(label,budget=65536):
    return verified_transfer(ON/label,cross_inputs(label)[0],budget)
def retry_transfer(folder,reg,arm,title,cfgs,initial,layout,devpoints,*,columns=None,measure=True,extra=None):
    """Match original GRPO pooling, starting with weights only. Validate each transfer."""
    m,st=initial[:2];before=m['semantic']
    q,rows=standard(dict(cfgs[0],course='retry-16-groups'),layout['base'],layout['family'],dict(ids_by_name(layout['retry'])))
    rows=rows_of(rows)
    l=new_learner(st['net'],cfgs[0])
    require(net_digest(l.net)==m['weights'] and not l.optim.state,'transfer')
    handlers=None
    if columns is not None:handlers=restrict(l.net,columns)
    tape=b'';h={};summary={};fn=fast112.Forward(l)
    for cfg in cfgs:
        require(cfg['method']=='grpo' and cfg['group']==4 and cfg['starts_per_batch']==16 and
                cfg['learning_rate']==l.optim.param_groups[0]['lr'] and cfg['selection_file']=='uniform-diagnostic.json','pooled program')
        name_=tag(title,cfg['budget'])
        set_retry(q,cfg,[])
        actual={k:cfg[k] for k in ('budget','method','group','starts_per_batch','origin','seed','course','learning_rate','selection_file')}
        actual['initial_tensors']=m['weights']
        opts=dict(columns=columns,layout=sha(pack(layout['retry'])),parent_at=m['end'],extra=extra or {})
        before,tape,h=block(folder,arm,title,actual,reg,before,l,q,h,rows,tape,options=opts,fit=NS['fit_pooled'],collect=fn)
        require(l.updates==q.i*2,'updates')
        out=dict(semantic=before,weights=net_digest(l.net),commands=l.commands,updates=l.updates,groups=q.i)
        if cfg['budget'] in devpoints and measure:
            saved=fingerprint(full(l,q,h))
            out['dev']=assess(folder,arm,name_,l)
            require(saved==fingerprint(full(l,q,h)),'dev altered training')
        summary[name_]=out
    return summary
def register_rx(label):
    folder=ON/label
    title,programs=cross_inputs(label);initial=rx_parent(label)
    details=dict(study='H-03',label=label,primary='0' not in label,ancestor=pair_input(initial),name=title,budgets=programs,
            input_type='own transfer at W8192 or A24576; new Adam',layout=read(LAYOUT/'verified.json')['raw'],
            measure=[65536],cutoff='complete groups, fixed command thresholds, all branches')
    print(label,paired_register(folder,details,[*ACTIVE_CODE,*raw_inputs(),X/'resolved.json']),flush=True)
def rx(label,arm):
    setup();folder=ON/label
    reg,spec=registered_spec(folder)
    title=spec['name'];programs=spec['budgets']
    initial=rx_parent(label)
    tags=[tag(title,c['budget'])+post for c in programs for post in ('','-dev')]
    opened=own_input(folder,arm,[*raw_inputs(),*layout_files(arm),*packed_parent(initial,arm),*peer_inputs(folder,tags)])
    state=source_receipt(initial,arm)
    require(receipt(state[0])==spec['ancestor'],'parent')
    layout,r=bundle(LAYOUT,arm);require(r['raw']==spec['layout'],'maps')
    outcomes=retry_transfer(folder,reg,arm,title,programs,state,layout,spec['measure'])
    save(folder/arm/'read-set.json',sorted(opened))
    save(folder/arm/'done.json',dict(registration=reg,label=label,outcomes=outcomes))
def run_rx(label):
    root=ON/label
    if (root/'verified.json').is_file():
        for cfg in cross_inputs(label)[1]:pair_input(transfer_input(label,cfg['budget']))
        return
    register_rx(label);run_pair(Path(__file__),root,[label])
def compare_all():
    outcomes={}
    for label in TREAT:
        root=ON/label
        name_=tag(cross_inputs(label)[0],65536)
        p=root/'A'/name_/'dev.json'
        require(digest(p)==read(root/'verified.json')['outcomes'][name_]['dev']['tape'],'registered record')
        outcomes[label]=read(p)
    pairs=[('W0','W1'),('A00','A10'),('A00','A01'),('A10','A11'),('A01','A11'),('A00','A11'),('W1','A11')]
    save(ON/'comparison.json',{a+'-'+b:compare(outcomes[a],outcomes[b]) for a,b in pairs})
if __name__=='__main__':
    if len(sys.argv)>2:rx(sys.argv[1],sys.argv[2])
    elif sys.argv[1]=='all':
        for name_ in TREAT:run_rx(name_)
        compare_all()
    else:run_rx(sys.argv[1])
