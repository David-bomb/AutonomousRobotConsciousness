"""M-51. Verify the 142 previously copied controls by physical generation.
Read only committed sources and their already separate objects. No optimization or rides.
"""
from scope112 import *
import cutlist112,progresscopy112 as prior
import confirmedstates112 as state
from collections import Counter
ENTRY=Path(__file__);C=prior.C;P=prior.BASE
OUT=C/'prior-coverage'/digest(ENTRY)[:10]
MANIFEST='19032fb6f71f1660147873a4dd3cd96ce4bf99c124d173b8b639ff3fe2aef3dc'
SEALED='b0a602d5a2abd98a181c8c44f78fc25cc54d03caa2b8df87093b091b85144e54'
E50='ed82a83d618ef1b7e19f7c899ce1719f50c4bdb08040d16d0bb10ab2f1f8f6ae'
TERM=C/'terminal-controls/83cb6da5d3'
PAIR=prior.PAIR/'alternative'
BASES={'0':prior.GROUP/'joint','return':PAIR/'A','matched-return':prior.GROUP/'return',
       **{str(i):prior.ORD/('input-'+str(i)) for i in range(1,9)}}
COUNTS={'0':26,'1':22,'2':18,'3':15,'4':12,'5':10,'6':8,'7':4,'8':3,'return':4,'matched-return':3}
def path_of(k,base=X):
    f=D/k
    require(k==name(f) and f.is_relative_to(base) and '..' not in f.parts and ':' not in k
            and permitted(f) and not cutlist112.forbidden(f),'outside authorized tree')
    return f
def document(p,h=None):
    signature=state.file(p)
    require(h is None or signature==h,'document '+name(p))
    data=read(p)
    require(sha(pack(data))==signature,'noncanonical or changed '+name(p))
    return data
def different(a,b,k):
    require(not os.path.samefile(a,b)and b.stat().st_nlink==1 and
            b.stat().st_size==k['bytes']and digest(b)==k['sha256'],'archive alias or damaged copy')
def exact(a,b,label):
    require(pack(a)==pack(b),label)
def previous():
    m=document(P/'3.json',MANIFEST);info=document(P/'verified.json',SEALED)
    exact(info,dict(**{k:v for k,v in m.items()if k not in ('files','actors','policy')},
         manifest=MANIFEST,procedure=state.file(prior.HERE)),'previous seal')
    require(len(m['files'])==m['entries']==2798 and len(m['actors'])==m['states']==142,'old count')
    objects={}
    for k,t in m['files'].items():
        src=path_of(k)
        h=state.file(src)
        require(t==dict(bytes=src.stat().st_size,sha256=h),'old source changed '+k)
        copy=state.canonical(prior.DATA/h)
        different(src,copy,t)
        require(objects.setdefault(h,t['bytes'])==t['bytes'],'object collision')
    require(len(objects)==m['objects']==2553 and sum(objects.values())==m['bytes'],'size')
    return m
def actor(m,gen):
    return dict(key=m['semantic'],parent=m['identity']['parent'],weights=m['weights'],
                parts=m['parts'],budget=m['end'],receipt=state.file(gen/'receipt.json'))
def validate_budget(c,end):
    stage,tag=c['branch'].rsplit('-',1)
    if tag.startswith('g'):
        require(c['unit']=='groups' and int(tag[1:])==c['limit']==end['groups'] and
                c['budget']==end['commands'] and c['nominal']>0 and c['observed_only'] is True,'group boundary')
        return dict(unit='groups',contract_unit=c['unit'],limit=c['limit'],nominal=c['nominal'],recorded=c['budget'])
    require(int(tag)==c['budget'],'numeric boundary')
    if c['unit']=='transform':
        require(c['stage']==stage and c['budget']==end['updates']==0,'transform budget')
        return dict(unit='transform',contract_unit=c['unit'],limit=0)
    if 'commands' in end:require(c['unit']=='groups' and c['budget']<=end['commands'],'incomplete commands')
    else:require(c['unit']=='updates' and c['stage']==stage and c['budget']==end['updates'],'incomplete updates')
    return dict(unit='commands' if 'commands'in end else 'updates',contract_unit=c['unit'],limit=c['budget'])
def confirm(rows,root,want,registration,parent,role,*,end=None,ct=None,external='full',seed=None):
    c=document(root/'contract.json',ct)
    if seed is not None:require(c['seed']==seed,'registered seed')
    claim,(m,_,__,___),gen=state.read_at(root,want,registration=registration,branch=root.name,
                   parent=parent,budget=c['budget'])
    require(not claim['refused'] and claim['contract']==sha(pack(c))and
            set(gen.iterdir())=={gen/x for x in state.FILES},'generation changed or surplus')
    if end is not None:exact(end,m['end'],'work at '+name(root))
    k=name(gen)
    require(k not in rows,'duplicate '+k)
    rows[k]=dict(role=role,external=external,physical=claim,actor=actor(m,gen),
                 proof=want,registration=registration,boundary=validate_budget(c,m['end']))
    return gen
def scheduled(rows,key,cost_hash):
    base=BASES[key];protocol=PAIR if key=='return' else base
    reg=state.file(protocol/'registration.json');issued=document(protocol/'verified.json')
    require(issued['registration']==reg,'protocol '+key)
    manifest=document(prior.COST/(key+'.json'),cost_hash)
    require(manifest['protocol']==key,'cost scope')
    found=0
    for stage,t in manifest['stages'].items():
        parent=t['parent']
        for z in t['points']:
            target=path_of(z['locus'])
            if target.is_relative_to(base):
                require(target.name=='contract.json'and target.parent.name.startswith(stage+'-'),'point path')
                root=target.parent
                confirm(rows,root,z['receipt'],reg,parent,key,ct=z['sha'])
                if key=='return':
                    other=issued['endpoints'][stage]
                    exact(other['signature'],z['receipt'],'A/B point')
                    twin=PAIR/'B'/root.relative_to(base)
                    confirm(rows,twin,other['signature'],reg,parent,'twin',end=other['end'],ct=z['sha'])
                found+=1
            parent=z['receipt']['key']
    require(found==COUNTS[key],'missing scheduled points '+key)
def dispersion(rows):
    a=prior.FUN;b=prior.EVAL
    spec=document(a/'registration.json')['spec']
    reg=state.file(a/'registration.json')
    frozen=document(a/'frozen.json')
    issued=document(b/'issued.json');v=document(b/'verified.json')
    owner=dict(generation=state.file(a/'frozen.json'),reg=state.file(b/'registration.json'))
    require(frozen['master']==reg and v['owner']==issued['owner']==owner and v['issued']==state.file(b/'issued.json')
            and v['control']==frozen['control']and v['active']==40 and v['reused']==0,'M-46 assignment')
    refs=frozen['proof']
    slots={f'{arm}/{i}'for arm in ['archive','rebuilt']for i in range(96001,96021)}
    require(spec['seeds']==list(range(96001,96021)) and spec['reference']==95002 and
            set(refs)==set(issued['observed'])==slots and set(issued['claims'])==
            {name(b/slot/'dev-start.json')for slot in slots},'M-46 coverage')
    for slot,h in sorted((refs|{'rebuilt/95002':frozen['control']}).items()):
        arm,n=slot.split('/');p=a/slot
        point=document(p/'frozen.json',h)
        require(point['arm']==arm and point['seed']==int(n) and point['clock']['order']==v['order'],'M-46 slot')
        root=p/'matched/M1-g17'
        c=document(root/'contract.json',point['contract'])
        require(c['before']==point['initial'],'M-46 initial')
        confirm(rows,root,point['proof'],reg,spec['actor'][arm]['semantic'],'M46-'+arm,
                end=point['end'],ct=point['contract'],seed=int(n))
        if slot not in slots:continue
        d=b/slot
        obs=document(d/'observed.json',issued['observed'][slot])
        pub=document(d/'dev-published.json',obs['marker'])
        require(obs['owner']==owner and obs['point']==h and issued['claims'][name(d/'dev-start.json')]==pub['start'],
                'M-46 cross-link')
        for k,f in [('start','dev-start.json'),('score','score.json'),('ledger','dev.json'),('capsule','dev-capsule.json')]:
            require(state.file(d/f)==pub[k],'M-46 published file')
        score=document(d/'score.json',pub['score'])
        require(all(score[k]==obs['score'][k] for k in ('tape','wins','weights')) and
                score['weights']==point['proof']['weights'] and score['tape']==pub['ledger'],'M-46 result')
    return dict(actors=41,markers=40,control=frozen['control'],issued=v['issued'],owner=owner)
def terminal(rows,old):
    reg=state.file(TERM/'registration.json')
    main=document(TERM/'registration.json')['spec']['primary']
    upstream=document(X/'late/E50/verified.json',E50)['proof']
    exact(main['E50'],upstream,'reference E50')
    reports=document(TERM/'trained.json')
    require(reports['registration']==reg and set(reports['reports'])==
            {'original','budget','expanded','repeat','fit_all','same_all'},'terminal scope')
    root=TERM/'start/hist/E50-0'
    require(document(TERM/'start/transform.json')==document(root/'contract.json'),'local E50 identity')
    start=[path_of(k,root)for k in old['actors'] if (D/k).parent==root]
    require(len(start)==1,'start E50')
    signature=state.sealed.receipt(document(start[0]/'receipt.json'))
    require(signature['weights']==upstream['weights'],'start E50 weights')
    confirm(rows,root,signature,reg,main['RN49']['key'],'terminal',external='weight-only',seed=95002)
    for k,h in reports['reports'].items():
        p=TERM/k
        if k=='original':
            anchor=document(TERM/'anchor.json',h)
            require(anchor['registration']==reg,'control parent')
            confirm(rows,p/'matched/M1-g17',anchor['proof']['control'],reg,upstream['key'],'terminal',seed=95002)
            continue
        outcome=document(p/'outcomes.json',h)
        require(k==outcome['case'] and outcome['registration']==reg,'terminal case')
        parent=upstream
        if k in ('fit_all','same_all'):
            point=document(p/'E50/verified.json',outcome['E50']['result'])
            freeze=document(p/'E50/freeze.json',point['freeze'])
            parent=point['receipt']['receipt']
            exact(freeze['signature'],parent,'E50 frozen receipt')
            confirm(rows,p/'hist/E50-0',parent,reg,main['RN49']['key'],'terminal',end=point['receipt']['end'])
        point=document(p/'M1/verified.json',outcome['M1']['result'])
        freeze=document(p/'M1/freeze.json',point['freeze'])
        require(outcome['state']==freeze['signature']==point['receipt']['receipt'] and
                parent==freeze['parent'] and outcome['same_start']==parent['weights'],'terminal M1')
        root=p/('matched/M1-g18'if k=='budget'else'matched/M1-g17')
        confirm(rows,root,outcome['state'],reg,parent['key'],'terminal',end=point['receipt']['end'])
def reconcile(rows,actors):
    require(set(rows)==set(actors),'generation set mismatch')
    for k,entry in rows.items():exact(actors[k],entry['actor'],'old binding '+k)
def repeated(rows):
    twins={'N49-16','RN49-1024','E50-0','M1-1024'}
    for field,n in [('key',138),('weights',137)]:
        same={}
        for path,r in rows.items():same.setdefault(r['actor'][field],set()).add((D/path).parent)
        expected=[{PAIR/'A'/t,PAIR/'B'/t}for t in twins]
        if field=='weights':expected.append({prior.FUN/'rebuilt/95002/matched/M1-g17',TERM/'original/matched/M1-g17'})
        require(len(same)==n and {frozenset(g)for g in same.values()if len(g)>1}==
                {frozenset(g)for g in expected},'unexplained repetition of '+field)
def review():
    fixed=state.fixed()
    old=previous();rows={}
    for k in ('0','return','matched-return','1','2','3'):
        scheduled(rows,k,old['files'][name(prior.COST/(k+'.json'))]['sha256'])
    m46=dispersion(rows)
    terminal(rows,old)
    reconcile(rows,old['actors']);repeated(rows)
    kinds=dict(Counter(v['role']for v in rows.values()))
    require(kinds=={'0':26,'1':22,'2':18,'3':15,'return':4,'matched-return':3,'twin':4,
            'M46-archive':20,'M46-rebuilt':21,'terminal':9},'wrong scope')
    require(sum(v['external']=='full'for v in rows.values())==141,'proof class')
    require(previous()==old and state.fixed()==fixed,'changed before release')
    return dict(driver=state.file(ENTRY),fixed=fixed,prior=MANIFEST,seal=SEALED,primary=E50,
          states=len(rows),keys=138,weights=137,entries=old['entries'],objects=old['objects'],bytes=old['bytes'],
          roles=kinds,records=rows,dispersion=m46,
          scope='Local integrity and membership. The transformed starting E50 has independent weight confirmation only. No causal inference or new dev rides.')
if __name__=='__main__':
    require(sys.argv[1:]in (['check'],['verify']),'mode')
    data=review();target=OUT/'verified.json'
    if sys.argv[1]=='verify':exact(document(target),data,'reread')
    else:
        require(not OUT.exists(),'fresh destination')
        save(target,data)
    require(document(target)==data,'reread')
    print(name(target),digest(target),data['states'],data['roles'],flush=True)
