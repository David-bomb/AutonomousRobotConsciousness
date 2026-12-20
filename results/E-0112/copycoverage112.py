"""M-51. Additional confirmed controls through the ninth data switch.
No active roots, no new rides. The previous 142 and the donor contracts are separate scopes.
"""
from scope112 import *
import cutlist112,priorcoverage112 as before
from priorcoverage112 import state,prior,C,document,exact,path_of
from collections import Counter
import copy
ENTRY=Path(__file__);BASE=C/'additional-coverage'/digest(ENTRY)[:10]
ORD=prior.ORD;STAGES=prior.STAGES
RECHECK=C/'stage-data/2d554e00ad'
ORIGINAL=C/'confirmed-coverage/5dac72955a'
REPORT=C/'trusted-reports/59b5782cfa/verified.json'
CLOSED={
    'prior':'cc3de9e90b6b21fa64d50fdfc705affd28873780415eb1daa191de8d6c067785',
    'prior_script':'63d6a41517c67c9bd0fc5b2c5880a5bba389b8b5179a9c10966bc2a4bcd48941',
    'local':'4245107a2dc2d0c088b20cdcca20874404d08cdf6dfa6859913e3a03d3316a56',
    'catalog':'b7b8cc21e8905b864cd847937f745f9ce7ee5d6a41667c07f43ef80a552d8922',
    'inventory':'7e0c436bcbea5ab33afa5b154f781d5ca46cfb1ed163202a8dc3ec7bd67b85fe',
    'before':'82c419d5866091ebb04ca6378c3134990a17e0444cd63ca5748ddc66aa313cb3',
    'master':'da9c7844de63e0d57c2a0f2790152c67daedb667dd90dda49f592ebaad733408',
    'fixed':'76663160f1203a0714517d882d0cc186e963684a324481c00dd957511bace8ea',
    'ordered':'ceba55016f1a4b46514865bc6ffb5d79212817cd50fe0d3a2d54246bf92c66e6',
    'reports':'63395b6ac821a9e01a66ffefd61e7a3cacfa79a3bbbba86a53bddf93d8a06d6d'}
SLOTS=['L38','D43','W44','W45','T46','A47','S47','W48','N49']
def only(root,expected=None):
    state.canonical(root)
    slots=list(root.glob('gen-*'))
    require(len(slots)==1 and (expected is None or slots[0]==expected),'ambiguous or missing '+name(root))
    gen=state.canonical(slots[0])
    require(re.fullmatch('gen-[0-9a-f]{32}',gen.name)and set(gen.iterdir())=={gen/k for k in state.FILES},'file set')
    for f in state.FILES:state.canonical(gen/f)
    return gen
def local(rows):
    v=document(REPORT,CLOSED['local']);base=document(ORIGINAL/'verified.json',CLOSED['catalog'])
    inv=document(ORIGINAL/'inventory.json',CLOSED['inventory'])
    require(v['prior']==CLOSED['catalog'] and v['inventory']==base['inventory']==CLOSED['inventory']and
            set(v['published'])==set(base['records'])==set(inv['bindings']),'inventory')
    ref=state.LOCAL
    desired={name(ref/a/str(i)/'independent'/state.TAG)for a in ('archive','rebuilt')for i in [95002,*range(96001,96021)]}
    require({k for k in base['records']if k.startswith(name(ref)+'/')}==desired,'local list')
    for k in sorted(desired):
        root=path_of(k,ref);a,n=root.relative_to(ref).parts[:2]
        r=base['records'][k]
        target=only(root,path_of(r['folder'],root))
        claim,(m,_,__,___),gen=state.participant(ref,a,int(n))
        exact(claim,r,'local physical state')
        require(gen==target and not claim['refused']and v['published'][k]['key']==claim['key']==m['semantic'],'local result')
        token=name(gen)
        require(token not in rows,'ambiguous local state')
        rows[token]=dict(role='local-'+a,external='full',physical=claim,actor=before.actor(m,gen),
                 proof=state.sealed.receipt(m),registration=m['identity']['registration'],
                 boundary=before.validate_budget(m['identity'],m['end']))
def tables():
    top=document(STAGES/'verified.json',CLOSED['reports']);allcost={}
    require(set(top['records'])==set('0123456789'),'stage set')
    for k,h in top['records'].items():
        item=document(STAGES/(k+'.json'),h)
        total=document(prior.COST/(k+'.json'),item['source'])
        require(item['declaration']==CLOSED['master'] and total['protocol']==k and
                len(item['stages'])==len(total['stages'])==20 and set(item['stages'])==set(total['stages']),'stages')
        exact(item['states'],{'R39':total['initial'],**{s:t['points'][-1]['receipt']for s,t in total['stages'].items()}},
              'stage signatures')
        allcost[k]=(total,item['source'])
    return allcost
def switches(rows,allcost):
    expected=set()
    for k in '45678':
        base=before.BASES[k]
        totals,h=allcost[k]
        for stage,group in totals['stages'].items():
            for z in group['points']:
                p=path_of(z['locus'])
                if not p.is_relative_to(base):continue
                require(p.parent.parent.parent==base/stage and p.parent.parent.name in ('matched','hist')and
                        p.name=='contract.json','role of scheduled generation')
                gen=only(p.parent)
                require(name(gen)not in expected,'duplicate point')
                expected.add(name(gen))
        before.scheduled(rows,k,h)
    require(set(rows)==expected and len(expected)==37,'switch snapshots')
    return expected
def same_transfer(first,second):
    require(set(first)==set(second)=={'key','weights','parts','tape','extra'}and
            {k for k in first if first[k]!=second[k]}=={'key'},'L38 cross-registration')
def anchor_rows(allcost,old):
    held=document(ORD/'before.json',CLOSED['before'])
    fixed=document(prior.COST/'fixed.json',CLOSED['fixed'])
    reg=document(ORD/'registration.json',CLOSED['master'])['spec']
    release=document(ORD/'verified.json',CLOSED['ordered'])
    require(len(held['files'])==release['copied']==823 and release['registration']==CLOSED['master']and
            reg['order']==SLOTS and set(fixed['stages'])==set(SLOTS) and len(release['trials'])==10,'order')
    roots={name(path_of(k).parent) for k in held['files'] if k.endswith('/state.pt')}
    overlap={k for k,r in old.items()if r['role']=='0'}
    require(len(roots)==41 and len(overlap)==26 and roots.intersection(old)==overlap,'prior overlap')
    points={};references={};base=allcost['9'][0]
    for i,(tag,prev) in enumerate(zip(SLOTS,['R39','R40','R43','R44','R45','R46','R47','R48','W48'],strict=True)):
        slot=str(i);alt=allcost[slot][0]['stages'][tag];g=fixed['stages'][tag]
        parent=base['initial'] if prev=='R39' else base['stages'][prev]['points'][-1]['receipt']
        here=RECHECK/tag
        own=state.file(here/'registration.json')
        result=document(here/'verified.json',held['files'][name(here/'verified.json')]['sha256'])
        anchor=ORD/'anchors'/(tag+'.json')
        a=document(anchor)
        tape=here/'fixed/dev.json'
        require(result['registration']==own==held['files'][name(here/'registration.json')]['sha256']and
                a['key']==tag==reg['plan'][i]['anchor']and a['parent']==parent and
                g['parent']==parent['key']and a['point']==g['points'][-1]['receipt']==result['fixed']['receipt']
                and a['cost']['conditional']==result['fixed']['end'],'anchor '+tag)
        require(name(tape)==a['data']and a['tape']==state.file(tape)==held['files'][name(tape)]['sha256']==g['dev']==alt['dev']
                ==result['fixed']['dev']['tape']and result['fixed']['dev']['weights']==a['point']['weights'],'anchor data')
        if i:
            dest=before.BASES[slot];registration=document(dest/'registration.json')
            v=document(dest/'verified.json')
            require(registration['spec']==dict(donor=a['point'],master=CLOSED['master'],plan=reg['plan'][i]) and
                    v['registration']==state.file(dest/'registration.json')and v['source']==state.file(anchor)
                    and set(v['rows'])==set(reg['plan'][i]['remaining']),'switch binding '+slot)
        else:
            exact(reg['first_release'],dict(local=a['point'],combined=alt['points'][-1]['receipt']),'entry transfer')
        references[tag]=dict(anchor=state.file(anchor),data=name(tape),tape=a['tape'],parent=parent['key'],
                             endpoint=a['point']['key'],cost=allcost[slot][1])
        upstream=g['parent']
        for z,y in zip(g['points'],alt['points'],strict=True):
            file=path_of(z['locus'],here)
            require(file.name=='contract.json' and file.parent.parent==here/('control' if tag=='T46'else'hist') and
                    held['files'][name(file)]['sha256']==z['sha'],'anchor contract')
            gen=only(file.parent)
            require(name(gen) in roots-overlap and all(held['files'][name(gen/x)]['sha256']==state.file(gen/x)
                    for x in state.FILES),'anchor generation')
            if i:exact(z,y,'referenced generation')
            else:same_transfer(z['receipt'],y['receipt'])
            before.confirm(points,file.parent,z['receipt'],own,upstream,'donor-'+tag,ct=z['sha'])
            upstream=z['receipt']['key']
    require(set(points)==roots-overlap and len(points)==15,'donor scope')
    for i,t in enumerate(release['trials']):
        m=allcost[str(i)][0]['stages']['M1']
        require(i==t['index'] and t['phase']==reg['plan'][i]['anchor']and t['sha256']==m['dev']and
            t['weights']==m['points'][-1]['receipt']['weights'] and t['wins']==m['wins'],'paired result')
    return points,references
def coverage(old,donors,new,expected):
    require(len(old)==142 and len(donors)==15 and len(set(old)|set(donors)|set(new))==236 and
            len(expected)==79 and set(new)==expected,'sets')
    counts=Counter(r['role']for r in new.values())
    require(counts=={'local-archive':21,'local-rebuilt':21,'4':12,'5':10,'6':8,'7':4,'8':3},'roles')
    for k,r in new.items():
        w=r['physical'];a=r['actor'];p=r['proof']
        require(k==w['folder'] and not w['refused']and a['receipt']==w['files']['receipt.json']and
            a['parent']==w['parent'] and a['key']==w['key']==p['key'] and a['parts']==w['parts']==p['parts']and
            a['weights']==w['weights']==p['weights']and p['extra']==w['files']['extra.json'],'cross-binding')
    return dict(counts)
def omissions(old,donors,new,expected):
    yes=[]
    for n in ('missing-local','missing-second-U46','extra','old-as-new','replacement','wrong-role','mixed-parts','wrong-weights'):
        x=copy.deepcopy(new)
        pick=next(k for k in x if x[k]['role']=='local-rebuilt')
        key=next(k for k in x if x[k]['role']=='4'and '/U46-128/'in k)
        if n=='missing-local':del x[pick]
        if n=='missing-second-U46':del x[key]
        if n=='extra':x[key+'!']=x[key]
        if n=='old-as-new':x[next(iter(old))]=x.pop(pick)
        if n=='replacement':x[key]=x[pick]
        if n=='wrong-role':x[pick]['role']='local-archive'
        if n=='mixed-parts':x[pick]['actor']['parts']={}
        if n=='wrong-weights':x[pick]['physical']['weights']='0'*64
        try:coverage(old,donors,x,expected)
        except ValueError:yes.append(n)
        else:raise ValueError('unchecked negative '+n)
    return yes
def inspect_all():
    guard=state.fixed()
    require(state.file(before.ENTRY)==CLOSED['prior_script'],'reader')
    old=document(before.OUT/'verified.json',CLOSED['prior'])['records']
    allcost=tables()
    donors,refs=anchor_rows(allcost,old)
    rows={};expected=switches(rows,allcost)
    local(rows)
    r=document(ORIGINAL/'verified.json',CLOSED['catalog'])
    expected.update(v['folder']for k,v in r['records'].items()if k.startswith(name(state.LOCAL)+'/'))
    counts=coverage(old,donors,rows,expected)
    tests=omissions(old,donors,rows,expected)
    require(guard==state.fixed() and allcost==tables(),'changed during inspection')
    return dict(driver=state.file(ENTRY),fixed=guard,anchors=CLOSED,records=rows,donors=donors,references=refs,counts=counts,
       negative=tests,unique=236,additional=len(rows),earlier=len(old),overlap=26,
       scope='Paths, roles and receipts. 15 donors are already in the 823-entry copy. 79 separate additional generations.')
if __name__=='__main__':
    require(sys.argv[1:]in (['check'],['verify']),'mode')
    data=inspect_all();target=BASE/'verified.json'
    if sys.argv[1]=='verify':exact(document(target),data,'reread')
    else:
        require(not BASE.exists(),'fresh destination')
        save(target,data)
    require(document(target)==data,'reread')
    print(name(target),digest(target),data['counts'],data['unique'],len(data['negative']),flush=True)
