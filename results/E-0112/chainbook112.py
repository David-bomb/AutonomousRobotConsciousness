"""Machine-readable chain of the actually consumed neural parents.
Link signed training points, not the most recent file in a directory. Separately include bank provenance.
"""
from scope112 import *
import bridge112 as loader
import devproof112 as dev
HERE=Path(__file__);OUT=X/'checks/live-chain'/digest(HERE)[:10]
PROG=read(X/'dependencies.json')['main']
FIX={'D25':('head',dev.HEAD.rsplit('-',1)[0],131072),
    'W28':('cross/W1','W1',8192),'A26':('cross/A11','A11',24576),
    'R28':('online/W1','grpo-g4-elite-warm-s95002-elite-transfer',65536),
    'R34':('online/A11','grpo-g4-own-achieved-more-s95002-achieved-elite-transfer',65536),
    'S37':('students/S37','S37',128),'H29':('students/H29','H29',2048),
    'H33':('students/H33','grpo-g4-suffix-policy-hard-s95002-elite-transfer',4096),
    'X23':('preparations/goal-count-all-extra','goal-count-all-extra',16384),
    'X32':('providers/goal-count-all-extra','grpo-g4-goal-count-all-extra-s95002-elite-transfer',65536),
    'S38':('students/S38','S38',2048)}
LATE='R39 L38 R40 D43 R43 W44 R44 W45 R45 T46 R46 A47 R47 S47 R48 W48 N49 RN49 U46 E50 M1'.split()
PLAN=list(FIX)+LATE
def get_path(k):
    if k in FIX:return FIX[k]
    require(k in LATE,'unknown branch')
    r=PROG[k]
    return 'late/'+k,k,(r['budget']if 'budget'in r else r['budgets'][-1]['budget'])
def tab(root):
    doc=read(root/'verified.json');reg=digest(root/'registration.json')
    require(doc['registration']==reg,'unsigned '+name(root))
    return dict(registration=reg,terminal=digest(root/'verified.json'))
def generation(root,tag,h,w):
    c=root/'A'/tag/'contract.json';t=read(c)
    require(t==read(root/'B'/tag/'contract.json') and t['registration']==h and t['branch']==tag,'cross contract')
    eq=[];record={}
    for arm in 'AB':
        contract,agreed=loader.contract_of(root,arm,tag,t['unit'],t['budget'])
        require(contract==t,'different contract')
        if t.get('codec')=='zlib':m,s,buf,_=loader.fetch(root,arm,tag,t['unit'],t['budget'])
        else:
            require(t['unit']=='commands' and root==X/'early' and 'codec' not in t,'raw early tape only')
            m,s,buf,_=loader.load(root/arm/tag,contract)
        require(agreed==loader.receipt(m),'paired receipt')
        eq.append((loader.receipt(m),m['end'],loader.fingerprint(s),sha(buf)))
        signed=[p for p in (root/arm/tag).glob('gen-*/COMMIT') if
            p.read_text('ascii').strip()==sha(pack(m)) and digest(p.parent/'receipt.json')==sha(pack(m))]
        require(len(signed)==1,'generation '+name(root)+tag)
        p=signed[0].parent
        require(digest(p/'state.pt')==m['state'],'file')
        record[arm]=dict(marker=name(p/'COMMIT'),receipt=digest(p/'receipt.json'),state_bytes=m['state'])
    require(eq[0]==eq[1]and t['parent']==w,'parent or peer '+name(root)+'/'+tag)
    return dict(tag=tag,parent=w,unit=t['unit'],budget=t['budget'],seed=t.get('seed'),signatures=record,contract=digest(c),
        key=m['semantic'],weights=m['weights'],parts=m['parts'],end=m['end'],tape=m['tape'],content=sha(buf),
        state=eq[0][2],teacher=t.get('teacher'),inputs=t.get('inputs'),course=t.get('tasks',t.get('data')))
def audit(until):
    require(until in PLAN,'bound')
    loader.torch.set_num_threads(1)
    a=X/'early';files=[];actors={};sources={};g=tab(a)
    r=read(a/'A/B00.json');h=digest(a/'A/B00.json')
    for arm in 'AB':
        require(read(a/arm/'B00.json')==r==read(a/'sync'/arm/'B00.json')and digest(a/arm/'B00.json')==h,'fresh')
    actors['B00']=dict(key=h,weights=r['weights'],schedule=r['schedule'],teacher=r['teacher'],initial=r['fresh'],role='seeded network')
    sources['early']=g
    for i in range(1,13):
        k='B%02d'%i;prev='B%02d'%(i-1)
        require(PROG[k]['parent']==prev,'chain')
        item=generation(a,k,g['registration'],actors[prev]['key'])
        require(item['unit']=='commands'and item['budget']==8192,'early')
        actors[k]=dict(item,home='early',parent_name=prev)
    require(actors['B12']['key']==read(a/'verified.json')['semantic'],'early key')
    for k in PLAN[:PLAN.index(until)+1]:
        key,prefix,maximum=get_path(k);root=X/key;sources[key]=tab(root);doc=read(root/'registration.json')
        parent=PROG[k]['parent'];w=actors[parent]['key'];first=w;ts=[]
        for arm in 'AB':
            lst=sorted(int(p.parent.name[len(prefix)+1:]) for p in (root/arm).glob(prefix+'-*/contract.json')
                    if p.parent.name[len(prefix)+1:].isdecimal())
            ts.append([n for n in lst if n<=maximum])
        require(ts[0]==ts[1]and ts[0]and ts[0][-1]==maximum,'exact boundary '+k)
        trail=[]
        for n in ts[0]:
            tag=prefix+'-'+str(n)
            state=generation(root,tag,sources[key]['registration'],w)
            require(state['budget']==n,'wrong generation')
            w=state['key'];trail.append(state)
        if k=='E50':require(state['teacher']==actors['U46']['key'],'second parent')
        actor=dict(state,home=key,origin=first,parent_name=parent,prior=trail[:-1],history_mode=PROG[k]['state_mode'],
                     historical_weight_file=PROG[k]['weight'],treatment=digest(root/'registration.json'))
        if k in ['S37','H29','S38']:
            teacher=X/'teachers'/('second' if k=='S38'else 'first')
            require(doc['spec']['teacher']==read(teacher/'verified.json')['result']==state['inputs'][1],'decisions')
            sources[name(teacher)]=tab(teacher)
        actors[k]=actor
        print(k,len(trail),maximum,w[:12],flush=True)
    report=dict(script=digest(HERE),validator=digest(Path(loader.__file__)),historical=digest(X/'dependencies.json'),actors=actors,sources=sources,
        through=until,panels='train and dev only. Controls do not initialize this path.',
        scope='Neural parentage and contracted data links. A and B are same-seed numerical repeats. Historical file hashes and live tensor digests are not interchangeable.')
    save(OUT/(until+'.json'),report)
    print(name(OUT),len(actors),len(sources),flush=True)
if __name__=='__main__':audit(sys.argv[1])
