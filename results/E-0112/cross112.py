"""Matched controls. No foreign checkpoint or calibration enters the primary 11 line."""
from offline112 import *
import gc
R28='grpo-g4-elite-warm-s95002-elite-transfer'
R34='grpo-g4-own-achieved-more-s95002-achieved-elite-transfer'
TREAT=['W1','W0','A11','A10','A01','A00']
TX={k:X/'cross'/k for k in TREAT}
def tagfit(label,budget):return label+'-'+str(budget)
def needs(label):
    return {'native':label[1]} | ({'goal':label[2]} if label[0]=='A' else {})
def w_parent(label):
    return (HEAD,tag(D25,131072),'groups',131072) if label[0]=='W' else (TX['W'+label[1]],tagfit('W'+label[1],8192),'updates',8192)
def contract(label):
    t=TX[label];initial=w_parent(label)
    donors=[fetch(initial[0],arm,*initial[1:])[0] for arm in ('A','B')]
    require(receipt(donors[0])==receipt(donors[1]),'same start')
    stages=W_BUDGET if label[0]=='W' else A_BUDGET
    banks={}
    for kind,on in needs(label).items():
        origin=PACKED if on=='1' else OLD
        report=read(origin/'verified.json')
        banks[kind]=report['detail'][kind] if on=='1' else report[kind]
        require(banks[kind]['original_check']==(on=='0'),'condition')
    spec=dict(label=label,primary='0' not in label,parent=donors[0]['semantic'],weights=donors[0]['weights'],state=donors[0]['parts'],banks=banks,
        sites=stages,seed=95002,rate=.0001,T=.25,grad_clip=1.,loss='weighted terminal reward x CE',batch=96,
        transfer='weights only' if label.startswith('W') else 'matching net/Adam/PCG/torch at W8192',dev=stages)
    print(label,paired_register(t,spec,[*BASELINE_CODE,Path(__file__),*raw_inputs()]))
def data_files(arm,label):
    files=[]
    for kind,value in needs(label).items():
        if value=='1':files+=layout_files(arm,PACKED)+fileset(PACKED/arm,kind)
        else:files+=[OLD/'verified.json',OLD/'registration.json',*fileset(OLD,kind)]
    return files
def assess(root,arm,title,l):
    with torch.random.fork_rng(devices=[0]):
        g=globals_rng()
        out=action_dev(l.net,root/arm/title)
        l.net.train();apply_rng(g)
    wait_peer(root,arm,title+'-dev',out)
    print(utc(),arm,title,out['wins'],out['weights'][:12],flush=True)
    return out
def fit_arm(label,arm):
    setup();t=TX[label];reg,spec=registered_spec(t)
    initial=w_parent(label);a=initial
    tags=[tagfit(label,n)+post for n in spec['sites'] for post in ('','-dev')]
    opened=own_input(t,arm,[*raw_inputs(),*data_files(arm,label),*parent_files(a[0],arm,a[1]),*peer_inputs(t,tags)])
    m,st,_,_=fetch(a[0],arm,*a[1:])
    require(m['semantic']==spec['parent'] and m['parts']==spec['state'],'initial state')
    banks={k:(history_bank(k) if v=='0' else now_bank(arm,k)) for k,v in needs(label).items()}
    require(all(v.id==spec['banks'][k]['file'] for k,v in banks.items()),'data files')
    dataset=Batch(banks['native'],banks.get('goal'))
    l=Fitting(st['net'])
    if label.startswith('A'):verify_off(st);l.restore(st)
    else:require(not l.optim.state and l.step==l.draws==0,'new Adam')
    require(net_digest(l.net)==spec['weights'],'input network')
    parent=m['semantic'];done={}
    for n in spec['sites']:
        title=tagfit(label,n)
        node,state,_,stats=advance_fit(dataset,t/arm,title,label,reg,parent,l,n,stop=t/'STOP')
        wait_peer(t,arm,title,receipt(node))
        parent=node['semantic']
        check=assess(t,arm,title,l)
        require(fingerprint(l.state())==fingerprint(state),'dev changed state')
        done[title]=dict(key=parent,stats=stats,dev=check)
    save(t/arm/'read-set.json',sorted(opened))
    save(t/arm/'done.json',dict(registration=reg,label=label,last=parent,records=done))
def pair_outcomes():
    out={}
    for first,second in [('W0','W1'),('A00','A10'),('A01','A11'),('A00','A01'),('A10','A11'),('A00','A11')]:
        for n in (W_BUDGET if first.startswith('W') else A_BUDGET):
            data=[]
            for title in (first,second):
                key=tagfit(title,n)
                root=TX[title]
                summary=read(root/'verified.json')['records'][key]
                path=root/'A'/key/'dev.json'
                require(summary['dev']['tape']==digest(path),'outcome hash')
                data.append(read(path))
            out[f'{first}-{second}-{n}']=compare(*data)
    save(X/'cross/paired.json',out)
def run_offline(label):
    if (TX[label]/'verified.json').exists():
        for arm in ('A','B'):
            for n in W_BUDGET if label.startswith('W') else A_BUDGET:fetch(TX[label],arm,tagfit(label,n),'updates',n)
        return
    contract(label);run_pair(Path(__file__),TX[label],[label])
if __name__=='__main__':
    if len(sys.argv)>2:fit_arm(sys.argv[1],sys.argv[2])
    elif sys.argv[1]=='all':
        for lab in TREAT:run_offline(lab)
        pair_outcomes()
    else:run_offline(sys.argv[1])
