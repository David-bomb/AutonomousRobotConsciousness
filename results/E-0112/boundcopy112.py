"""M-51. Incremental uncompressed supplement for completed control branches only.
No ML imports. Keep prior copies and original states unchanged. Each role points to its own record.
"""
from scope112 import *
import cutlist112,controlcopy112 as draft
from controlcopy112 import prev,disk,shutil
import stat,copy
ENTRY=Path(__file__);C=prev.C;OUT=C/'bound-controls'/digest(ENTRY)[:10];DATA=OUT/'files'
ORD=prev.ORD;P=prev.BASE;FOLD=draft.FOLD;COST=prev.COST;STAGES=prev.STAGES
PRE=C/'prior-coverage/63d6a41517/verified.json';MORE=C/'additional-coverage/8b11ebea3f/verified.json'
EX=C/'exclusive-extra/36d6b98fc3/registration.json';INTENT=C/'concurrent-intent/3fac816620/verified.json'
WRAP=C/'start-binding/7aefed271f';AUTH=C/'assigned-evidence/2b9b60c762'
GATE=C/'frozen/86ef581d0a';INIT=C/'initial-weights/9297c2841a/reference.json'
PREV='cc3de9e90b6b21fa64d50fdfc705affd28873780415eb1daa191de8d6c067785'
EXTRA='fd1e0eda416520d5fa917d8da7545e524004008efa23c1865ef14a9aff913e0e'
CLAIMS={'tail':7,'joint':19,'pair':8,'return':3,'1':17,'2':15,'3':13,'4':11,'5':9,'6':7,'7':4,'8':3,'local':40}
WRAPPED={'6':'f55e50f72cbdcb5aabb497c10d891ad3e95cce0fe2f6042042a8920fb781bb77',
         '7':'1db30523800a9c94fb84a24055e55458f07265ecb4837b4d02ac557666459d72',
         '8':'4f8df24400ad115cd797d9f40a544d216d05dd42c2335e8bd9bcd5efc7f0c175'}
GUID=C/'protected-orders/08101dbad2'
ALLOWED={F/'family-frontier/train.json',F/'service-skills-v1/train.json',F/'skillorder48/registration.json',
         e(18)/'data/dev.jsonl',F/'service-diagnosis-dev-20261215/required-dev.csv',F/'axisstart49/east128/0/weights.pt'}
def external():
    signed={}
    def bind(k,h):
        p=D/k
        require(name(p)==k and '..'not in p.parts,'external path')
        if not p.is_relative_to(X):require(signed.setdefault(k,h)==h,'external signatures')
    for f,tag in [(draft.LOCK/'plan.json','sources'),(draft.SEED/'local/registration.json','source'),
                  (FOLD/'registration.json','inputs'),(GATE/'registration.json','source'),
                  (ORD/'registration.json','source'),(GUID/'registration.json','software')]:
        for k,h in read(safe(f))[tag].items():bind(k,h)
    for k,row in read(safe(ORD/'before.json'))['files'].items():bind(k,row['sha256'])
    require(len(signed)==115 and {D/k for k in signed if not k.endswith('.py')}==ALLOWED and
            sha(pack(signed))=='bbf76b37abf274fdee92b80af10de89d503e642903dfbf31d7e1beb771d3bb33','external list')
    for k,h in signed.items():require(digest(safe(D/k))==h,'external hash')
    def limit(event,args):
        if event!='open' or not isinstance(args[0],(bytes,str)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if (p.is_relative_to(R)or p.is_relative_to(D/'maze'))and not p.is_relative_to(X):
            require(name(p)in signed,'undeclared external read')
    sys.addaudithook(limit)
    return signed
def destination():
    safe(C)
    for d in (OUT.parent,OUT):
        try:d.lstat()
        except FileNotFoundError:continue
        require(safe(d).is_dir(),'invalid output')
def safe(p):
    require(p.is_relative_to(D) and '..'not in p.parts and ':' not in name(p) and permitted(p)and not cutlist112.forbidden(p)
            and (p.is_relative_to(X) or p.suffix=='.py' or p in ALLOWED),'scope')
    for f in reversed([p,*p.parents]):
        if not f.is_relative_to(D):continue
        info=f.lstat()
        require(not stat.S_ISLNK(info.st_mode)and not getattr(info,'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT,'link')
    require(p.resolve(strict=True)==p,'noncanonical')
    return p
def resolve(k,base=X):
    p=D/k
    require(k==name(p)and p.is_relative_to(base),'outside manifest')
    return safe(p)
def add(out,p,h=None):
    safe(p)
    if p not in out:
        require(p.is_file()and p.suffix not in ('.tmp','.part','.zip'),'incomplete or container')
        out[p]=dict(bytes=p.stat().st_size,sha256=digest(p))
    r=out[p]['sha256']
    require(h is None or h==r,'different input '+name(p))
    return r
def doc(out,p,h=None):
    sig=add(out,p,h);data=read(p)
    require(sha(pack(data))==sig,'changed document '+name(p))
    return data
def distinct(src,dst,row):
    safe(dst)
    require(dst.is_file() and not os.path.samefile(src,dst) and dst.stat().st_nlink==1 and
            dst.stat().st_size==row['bytes']and digest(dst)==row['sha256'],'separate object '+name(src))
def prior_objects(out,previous,controls,extra):
    manifest=doc(out,P/'3.json',previous['prior'])
    receipt=doc(out,P/'verified.json',previous['seal'])
    require(receipt['manifest']==previous['prior']and len(manifest['files'])==2798,'prior release')
    plan=doc(out,ORD/'registration.json',extra['anchors']['master'])
    held=doc(out,ORD/'before.json',extra['anchors']['before'])
    require(held['main']==digest(disk.BASE/'M1.json')and len(held['files'])==823,'earlier references')
    require(previous['dispersion']['markers']==40 and previous['dispersion']['actors']==41,'M46')
    for root,ledger in [(P,manifest),(ORD,held)]:
        objects=set()
        for k,r in ledger['files'].items():
            f=resolve(k,X if root==P else D);h=digest(f)
            require(dict(bytes=f.stat().st_size,sha256=h)==r,'earlier binding '+k)
            distinct(f,root/'files'/h,r)
            objects.add(h)
        require(len(objects)==ledger['objects'],'older copy count')
    for k,h in plan['source'].items():
        if k==name(ORD/'before.json'):require(h==extra['anchors']['before'],'prior orders')
        else:require(held['files'][k]['sha256']==h,'omitted external dependency')
    overlap=set(controls['actors'])&set(manifest['actors'])
    require(not overlap and not set(controls['actors'])&set(extra['donors']),'republished state')
    for f in (prev.FUN/'frozen.json',prev.EVAL/'registration.json',prev.EVAL/'issued.json',prev.EVAL/'verified.json'):
        add(out,f,manifest['files'][name(f)]['sha256'])
    return manifest
def bind_roles(actors,records):
    require(len(actors)==len(records)==79 and set(actors)==set(records),'both directions')
    for k,item in records.items():
        p=D/k
        role=('local-'+p.relative_to(draft.SEED/'local').parts[0] if p.is_relative_to(draft.SEED/'local')
              else p.relative_to(ORD).parts[0].removeprefix('input-'))
        require(item['role']==role and item['physical']['folder']==k and
                pack(item['actor'])==pack(actors[k]),'wrong assignment '+k)
def check_states(out,actors,records):
    bind_roles(actors,records)
    for k,item in records.items():
        g=resolve(k);f=item['physical']
        require(set(g.iterdir())=={g/n for n in f['files']}and set(g.parent.glob('gen-*'))=={g},'ambiguous state')
        add(out,g.parent/'contract.json',f['contract'])
        for n,h in f['files'].items():add(out,g/n,h)
def tests(actors,records):
    done=[]
    for case in ('missing','exchange-roles','exchange-states','exchange-folders','replaced-budget'):
        a=copy.deepcopy(actors);r=copy.deepcopy(records)
        k=next(k for k in r if r[k]['role']=='local-archive')
        j=next(k for k in r if r[k]['role']=='local-rebuilt')
        if case=='missing':del a[k]
        if case=='exchange-roles':r[k]['role'],r[j]['role']=r[j]['role'],r[k]['role']
        if case=='exchange-states':a[k],a[j]=a[j],a[k]
        if case=='exchange-folders':r[k]['physical']['folder'],r[j]['physical']['folder']=j,k
        if case=='replaced-budget':a[k]['budget']={}
        try:bind_roles(a,r)
        except ValueError:done.append(case)
        else:raise ValueError('missing negative '+case)
    return done
def add_markers(out,previous,controls):
    control=doc(out,INTENT,'edb187b368a3ea8e1d12b3f24e3a85a5caf1aa5afe0932a51ab114f241f5eb2c')
    reg=doc(out,EX,'cb78edcf4f9e662d2ec3587ab1ca9593ad6eab798c14ad5df235c8dc4e986656')
    require(reg['control']==digest(INTENT)and set(control['records'])=={'once112','sealedfreeze112'},'exclusive controls')
    for source in (control['files'],reg['sources']):
        for k,h in source.items():add(out,resolve(k),h)
    for k,data in control['records'].items():
        old,fresh=data['previous'],data['exclusive']
        require(old['first_commands']==200 and not old['denied']and fresh['denied']and fresh['first_commands']==100 and
                fresh['independent']==100 and len(fresh['claims'])==3,'controlled duplication')
        for s,h in fresh['claims'].items():add(out,resolve(s,INTENT.parent/k/'exclusive'),h)
    require((previous['claims']|controls['claims'])==CLAIMS and sum(CLAIMS.values())==156,'intent counts')
    seen=set()
    for label,count in CLAIMS.items():
        p=prev.LABEL/(label+'.json')
        t=doc(out,p,previous['files'].get(name(p),{}).get('sha256'))
        require(t['registration']==digest(EX) and t['count']==count==len(t['claims']) and t['name']==label
                and t['script']==digest(X/'claimtrack112.py'),'claim count or owner')
        for s,h in t['sources'].items():add(out,resolve(s),h)
        for k,a in t['claims'].items():
            f=resolve(k);d=f.parent
            require(k not in seen and f.name in ('dev-start.json','evaluation-start.json'),'assignment set')
            seen.add(k)
            add(out,f,a['marker'])
            add(out,d/('dev-published.json' if f.name=='dev-start.json'else'evaluation-proof.json'),a['release'])
            score=doc(out,d/'score.json')
            require(score['weights']==a['actor']and score['tape']==a['tape']==digest(d/'dev.json'),'claim link')
            # The full ledgers are in the previous or incremental file list.
            require((d/'dev.json' in out and out[d/'dev.json']['sha256']==a['tape'])or
                    previous['files'][name(d/'dev.json')]['sha256']==a['tape'],'claim file list')
    require(len(seen)==156,'unique issued markers')
    plan=doc(out,WRAP/'registration.json','27f81e0d89777705a7385c702bb6500b377529163ca0ee561da226750996a31e')
    add(out,X/'lockedorders112.py',plan['entry'])
    g=doc(out,GUID/'registration.json',plan['authority'])
    add(out,X/'guidedorders112.py',g['controller'])
    add(out,ORD/'input-5/verified.json',g['previous'])
    require(plan['kernel']==g['controller'] and g['master']==digest(ORD/'registration.json')and
            g['archive']==digest(ORD/'before.json') and g['authority']==digest(EX) and
            set(g['plans'])==set(plan['modes'])==set(WRAPPED) and len(g['software'])==53 and len(g['probe'])==9,
            'protected-orders registration')
    for f,h in g['software'].items():add(out,resolve(f,D),h)
    for f,h in g['probe'].items():add(out,resolve(name(X/f),C),h)
    for k,h in WRAPPED.items():
        listing=g['plans'][k];home=ORD/('input-'+k)
        enrollment=doc(out,home/'registration.json')['spec']
        guard=doc(out,GUID/('started-'+k+'.json'))
        proof=doc(out,GUID/(k+'.json'))
        steps=plan['modes'][k]
        require(listing['plan']==enrollment['plan']==read(ORD/'registration.json')['spec']['plan'][int(k)] and
                listing['plan']['remaining']==steps and listing['anchor']==digest(ORD/'anchors'/(listing['plan']['anchor']+'.json'))
                and guard['guard']==plan['authority'] and listing['targets']==[name(home/s/'evaluation-start.json')for s in steps]
                and guard['targets']==sorted(listing['targets']),'signed targets')
        require(proof['launch']==digest(GUID/('started-'+k+'.json')) and proof['proof']==dict(outcome=digest(home/'verified.json'),
                registration=plan['authority'],claims=digest(AUTH/(k+'.json')),count=len(steps)),'signed step')
        result=doc(out,WRAP/(k+'-result.json'),h)
        op=doc(out,WRAP/(k+'-opening.json'))
        key='progressive112-run-'+k
        require(op['expected']==result['launch'] and op['plan']==result['plan']==digest(WRAP/'registration.json')
                and op['key']==result['key']==key and result['actor_count']==CLAIMS[k]==len(plan['modes'][k]),'opening')
        for s,v in result['files'].items():add(out,resolve(s,C),v)
        data=doc(out,AUTH/(k+'.json'))
        add(out,X/'issuedcheck112.py',data['source'])
        t=prev.LABEL/(k+'.json')
        require(data['declaration']==digest(t) and data['count']==CLAIMS[k] and set(data['groups'])=={key},'receipt')
        rec=data['groups'][key]
        require(rec['guard']==plan['authority']==op['authority'] and rec['claims']==rec['reported']==
                {s:v['marker']for s,v in read(t)['claims'].items()}and set(rec['external'])==set(rec['claims']),'claims')
        for s,(f,v) in rec['external'].items():
            require(result['files'][f]==v,'external binding')
            add(out,resolve(f,C/'assigned-before-measurement'),v)
    return dict(issued=len(seen),separate_order_fixed=40,external_late=14,negative_markers=6)
def comparisons(out,more):
    a=more['anchors']
    doc(out,COST/'fixed.json',a['fixed'])
    for stage,r in more['references'].items():add(out,ORD/'anchors'/(stage+'.json'),r['anchor'])
    top=doc(out,STAGES/'verified.json',a['reports'])
    ordered=doc(out,ORD/'verified.json',a['ordered'])
    require(len(ordered['trials'])==10 and len(more['references'])==9,'anchors')
    costs={}
    for k,h in top['records'].items():
        stage=doc(out,STAGES/(k+'.json'),h)
        costs[k]=doc(out,COST/(k+'.json'),stage['source'])
    report=doc(out,FOLD/'verified.json','e7b5e59a36ad7025953b3a83437c6ac6e466a3e21d424f9ad7849192e6f4a0af')
    plan=doc(out,FOLD/'registration.json',report['registered'])
    require(report['stage_report']==a['reports'] and set(report['subjects'])==set('012345678')and
            plan['cohorts']==list(range(9)),'M-49 registration')
    for k,h in plan['inputs'].items():add(out,resolve(k,D),h)
    evidence={}
    for k,h in report['subjects'].items():
        case=doc(out,FOLD/(k+'.json'),h)
        home=prev.GROUP/'joint'if k=='0'else ORD/('input-'+k)
        authority=doc(out,home/'verified.json',case['record'])
        table=authority['records'if k=='0'else'rows']
        require(case['case']==int(k) and case['registration']==report['registered']and
                set(case['refs'])=={'E50','RN49'},'fold identity')
        for tag,r in case['refs'].items():
            point=costs[k]['stages'][tag]['points'][-1]
            q=home/tag;src=doc(out,q/'verified.json',table[tag])
            freeze=doc(out,q/'freeze.json',r['freeze'])
            proof=doc(out,q/'evaluation-proof.json',r['proof'])
            score=doc(out,q/'score.json',proof['score'])
            require(table[tag]==r['authority'] and src['freeze']==proof['seal']==r['freeze'] and
                    r['receipt']==src['receipt']['receipt']==freeze['signature']==point['receipt'] and
                    r['contract']==point['sha'] and r['score']==score==src['receipt']['dev'] and
                    score['weights']==r['receipt']['weights'] and score['tape']==costs[k]['stages'][tag]['dev'],'fold link')
            add(out,resolve(point['locus'],q),r['contract'])
            for f,signature in [('dev.json',score['tape']),('evaluation.bin',proof['capsule']),
                                ('public.npz',score['frames']['inputs']),('links.json',score['frames']['indexes'])]:
                require(digest(safe(q/f))==signature,'existing evidence '+name(q/f))
            evidence[k+'/'+tag]=dict(key=r['receipt']['key'],dev=score['tape'],score=proof['score'],evidence=h)
    require(len(evidence)==18,'fold scope')
    return evidence
def initial(out):
    test=doc(out,INIT,'7940c59e818c08cfa34ea63b81aa68adfaecd618e32fde2a1b690850d79ce037')
    add(out,X/'initverify112.py',test['entry']);add(out,X/'spread112.py',test['source'])
    gate=doc(out,GATE/'verified.json',test['main'])
    add(out,X/'late/terminal.json',gate['terminal']);add(out,X/'late/M1/paired.json',gate['paired'])
    m=doc(out, GATE/'registration.json',gate['registration'])
    for f,h in m['source'].items():add(out,resolve(f,D),h)
    reg=doc(out,X/'late/M1/verified.json',m['spec']['freeze'])
    add(out,X/'late/M1/registration.json',reg['registration'])
    control=test['control']
    add(out,X/'early/registration.json',control['reg'])
    require(control['seed']==95002 and len(control['source'])==5,'initial control')
    for arm in 'AB':
        add(out,GATE/(arm+'.json'),gate['replay'])
        p=X/'early'/arm
        add(out,p/'done.json',control['done'])
        b=doc(out,p/'B00.json',control['metadata'])
        first=doc(out,p/'B01/contract.json')
        require(control['actor']['initial']==b['fresh']==first['initial']and control['actor']['weights']==b['weights']and
                first['parent']==control['metadata'],'GRPO initialization')
        for k,z in control['source'].items():
            c=doc(out,p/k/'contract.json')
            require({n:c[n]for n in z}==z and c['registration']==control['reg'],'initial decks')
            if k=='S1':require(c['initial']==control['teacher']['initial']and c['parent']=='RANDOM','fresh teacher')
    return dict(reference=digest(INIT),main=test['main'],control=control['seed'],arms=2)
def required(files,actors,records,links):
    bind_roles(actors,records)
    needed=[GUID/'registration.json',EX,INTENT,INIT,PRE,MORE,FOLD/'registration.json',FOLD/'verified.json',ORD/'registration.json',ORD/'before.json',
            COST/'fixed.json',prev.FUN/'frozen.json',prev.EVAL/'issued.json',prev.EVAL/'verified.json',GATE/'verified.json']
    needed.extend(FOLD/(str(i)+'.json')for i in range(9))
    needed.extend(ORD/('input-'+str(i))/'registration.json'for i in range(1,9))
    needed.extend(ORD/'anchors'/(k+'.json')for k in links)
    needed.extend(AUTH/(k+'.json')for k in WRAPPED)
    needed.extend(WRAP/(k+'-result.json')for k in WRAPPED)
    for p in needed:require(name(p)in files,'required proof '+name(p))
    for k,item in records.items():
        gen=D/k;r=item['physical']
        for f,h in [(gen.parent/'contract.json',r['contract']),*[(gen/n,v)for n,v in r['files'].items()]]:
            require(files.get(name(f),{}).get('sha256')==h,'missing state file')
def full():
    before=doc({},MORE,EXTRA)
    old=doc({},PRE,PREV)
    require(before['anchors']['prior']==PREV and old['states']==142 and before['unique']==236,'verified ledgers')
    controls=draft.evidence('orders')
    out={resolve(k,D):v for k,v in controls['files'].items()}
    add(out,ENTRY);add(out,MORE,EXTRA);add(out,PRE,PREV)
    add(out,X/'copycoverage112.py',before['driver']);add(out,X/'priorcoverage112.py',old['driver'])
    add(out,X/'controlcopy112.py','943539f89a17a7a78292c79bba1e06925fd0483aa45221d3b498602788fbc436')
    for s,h in old['fixed']['refs'].items():add(out,X/s,h)
    add(out,X/'confirmedstates112.py',old['fixed']['driver'])
    for k,p in [('catalog',C/'confirmed-coverage/5dac72955a/verified.json'),
                ('inventory',C/'confirmed-coverage/5dac72955a/inventory.json'),
                ('local',C/'trusted-reports/59b5782cfa/verified.json')]:add(out,p,before['anchors'][k])
    for n in ('confirmedreports','confirmedcoverage','confirmedchecks','claimtrack','seedactions','initverify','progressive',
              'pathstages','latetotals','fitguard','ordermask','restorelinks','traceguard','linkedparams'):
        add(out,X/(n+'112.py'))
    manifest=prior_objects(out,old,controls,before)
    anchors=before['references']
    records=before['records'];actors=controls['actors']
    check_states(out,actors,records)
    receipts=add_markers(out,manifest,controls)
    folds=comparisons(out,before)
    initial_state=initial(out)
    for i in '12345678':
        f=ORD/('input-'+i)/'registration.json'
        spec=doc(out,f)['spec']
        require(spec['master']==before['anchors']['master']and spec['donor']['key']==anchors[spec['plan']['anchor']]['endpoint'],
                'unrelated switch')
    files={name(p):r for p,r in sorted(out.items())}
    require({k.rsplit('/',1)[0]for k in files if k.endswith('/state.pt')}==set(actors),'extra snapshots')
    required(files,actors,records,anchors)
    negative=tests(actors,records)
    for p in (GUID/'registration.json',EX,FOLD/'0.json',ORD/'anchors/L38.json',INIT,WRAP/'7-result.json',prev.EVAL/'issued.json',
              D/next(iter(records))/'state.pt'):
        missing=files.copy();del missing[name(p)]
        try:required(missing,actors,records,anchors)
        except ValueError:negative.append('without '+name(p))
        else:raise ValueError('unchecked omission')
    objects={}
    for k,r in files.items():
        h=r['sha256']
        require(objects.setdefault(h,r['bytes'])==r['bytes'],'inconsistent size')
        p=resolve(k,D)
        require(not p.is_relative_to(OUT) and dict(bytes=p.stat().st_size,sha256=digest(p))==r,'source drift '+k)
    return dict(driver=digest(ENTRY),phase='orders',previous={name(P/'3.json'):old['prior'],name(ORD/'before.json'):before['anchors']['before'],
           name(disk.BASE/'M1.json'):manifest['prior']},files=files,entries=len(files),objects=len(objects),bytes=sum(objects.values()),
           actors=actors,states=len(actors),receipts=receipts,folds=folds,reference=initial_state,donors=anchors,claims=CLAIMS,
           negative=negative,scope='Use together with the named earlier manifests and their separate objects. The 15 donor states are in the earlier copy. Active roots and cut are excluded.')
def copy_or_verify(data,mode):
    need=data['bytes']
    if mode=='copy':
        require(not DATA.exists() and not (OUT/'copied.json').exists()and
                shutil.disk_usage(X).free>need+2_000_000_000,'space or existing destination')
        DATA.mkdir()
    safe(DATA)
    seen=set()
    for k,r in data['files'].items():
        src=resolve(k,D);h=r['sha256'];f=DATA/h
        if mode=='copy' and h not in seen:
            require(not f.exists()and save(f,src.read_bytes())==h,'object exists or source changed')
        distinct(src,f,r)
        require(digest(src)==h,'changed after inventory')
        seen.add(h)
    require(len(seen)==data['objects'] and set(DATA.iterdir())=={DATA/h for h in seen},'copy contents')
    return dict(objects=len(seen),entries=data['entries'],bytes=need,states=data['states'],markers=data['receipts'],
           earlier=data['previous'],negative=len(data['negative']),policy='Uncompressed independent files, SHA-256 verified.')
def run(mode,h=None):
    require(mode in ('inspect','copy','verify') and ((mode=='inspect' and h is None)or (mode!='inspect' and
            isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h))),'mode')
    destination()
    target=OUT/'inventory.json'
    if mode=='inspect':require(not OUT.exists()and safe(C)==C,'fresh scope')
    else:require(digest(safe(target))==h,'not the agreed inventory')
    ext=external()
    data=full()
    data['external']=ext
    brief={k:data[k]for k in ['states','entries','objects','bytes','receipts']}
    if mode=='inspect':
        require(not OUT.exists(),'fresh destination')
        address=save(target,data)
        require(digest(safe(target))==address and read(target)==data,'inventory write')
        print(name(target),address,brief,len(data['negative']),flush=True)
        return
    require(digest(target)==h and read(target)==data,'inventory drift')
    receipt=copy_or_verify(data,mode)
    receipt.update(inventory=h,driver=digest(ENTRY))
    if mode=='copy':
        signature=save(OUT/'copied.json',receipt)
    else:
        require(digest(safe(OUT/'copied.json'))==sha(pack(receipt)) and not (OUT/'verified.json').exists(),'independent read')
        signature=save(OUT/'verified.json',dict(receipt=receipt,copy=digest(OUT/'copied.json')))
    print(name(OUT),mode,signature,brief,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
