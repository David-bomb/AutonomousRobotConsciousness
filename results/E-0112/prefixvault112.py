"""M-67. Immutable independent copy of the interrupted roots before continuing.
Hash bytes only. Do not initialize a learner, issue an evaluation or edit an old record.
"""
from scope112 import *
import cutlist112,stat,shutil
ENTRY=Path(__file__);C=X/'checks';BASE=C/'fresh-teachers/29157097d4';R0=C/'dispersion/fcd9cbfbda/roots'
OUT=C/'interrupted-teachers'/digest(ENTRY)[:10];DATA=OUT/'files';PLAN=OUT/'inventory.json'
REG='bd54c46b1cfc35f50a7dfbaa04c5094201f611ebe0bb67db9c1e0a3aab4ff83a'
ORIG='500d57c67ee917d219bb7816b4cac489891a92d2c4d2a2ffebd8afd989fa9089'
EVENT='2c4479004906bfd983c22a0fc35bcf537213cbc02956376ba81695e9358339ec'
EXPECT={'96101':(19,'normal4',1325774,47919),'96102':(20,'normal5',1407899,51494)}
LIMIT={R/k for k in ('E-0018/data/dev.jsonl','E-0093/data/train.jsonl','E-0095/data/manifest.json',
       'E-0095/data/train.jsonl','E-0096/train.jsonl','E-0099/train.json','E-0100/training-bank.json',
       'E-0103/service-diagnosis-dev-20261215/required-dev.csv')}
def safe(p,must=True):
    require(p.is_relative_to(D)and '..'not in p.parts and ':' not in name(p)and permitted(p)and
            not cutlist112.forbidden(p)and (p.is_relative_to(X)or p.suffix=='.py'or p in LIMIT),'outside vault scope')
    for d in reversed([p,*p.parents]):
        if not d.is_relative_to(D):continue
        try:v=d.lstat()
        except FileNotFoundError:
            require(not must,'absent '+name(d))
            return p
        require(not stat.S_ISLNK(v.st_mode)and not getattr(v,'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT,'alias')
    require(p.resolve(strict=True)==p,'noncanonical '+name(p))
    return p
def verify_file(p,want=None):
    safe(p)
    require(p.is_file()and p.suffix not in ('.tmp','.part','.zip','.env')and
            (not p.is_relative_to(R0)or p.stat().st_nlink==1),'invalid file '+name(p))
    h=digest(p)
    require(want is None or h==want,'signature '+name(p))
    return h
def tree(p):
    for f in sorted(safe(p).iterdir()):
        safe(f)
        if f.is_dir():yield from tree(f)
        else:yield f
def initial():
    first={name(p):verify_file(p)for p in tree(R0)}
    launch={name(p):verify_file(p)for p in tree(BASE)}
    require(len(first)==292 and len(launch)==6 and sha(pack(first))==ORIG and sha(pack(launch))==EVENT,
            'interrupted inputs or evidence changed')
    return first|launch
def signature(meta):
    return dict(key=meta['semantic'],weights=meta['weights'],parts=meta['parts'],tape=meta['tape'],extra=meta['extra'])
def low5(n,cert,point,reg,authority):
    root=R0/n/'A';folder=root/'low5';log=D/cert['path']
    require(log.parent==R0 and log.name.startswith(n+'-')and log.suffix=='.log' and cert['seed']==n,'stdout')
    safe(log);where=log.stat()
    require((where.st_dev,where.st_ino,where.st_nlink)==(cert['dev'],cert['inode'],1),'physical log')
    data=log.read_bytes();lines=data.splitlines()
    require(data.endswith(b'\n')and b'INTENTS45' not in data and
            len([s for s in lines if b' sealed 'in s])==EXPECT[n][0],'worker partial record')
    marker=folder/'dev-start.json';token=name(marker);w=root/'measurement-ownership'/(sha(token.encode())+'.json')
    receipt=read(w);payload=read(marker);publication=read(folder/'dev-published.json');body=read(folder/'dev-capsule.json')
    require(receipt['key']=='seedguard112-one-roots-'+n and receipt['authority']==authority and
            receipt['guard']==REG and receipt['claims']=={token:digest(marker)} and receipt['request']==payload and
            [s for s in lines if b'OWNER50'in s]==[b'OWNER50 '+pack(receipt)] and w.read_bytes()==pack(receipt),'owner')
    require(payload['weights']==point['weights'] and payload['folder']==name(folder) and
            payload['owner']==dict(cohort=reg,protocol='roots',registration=digest(R0/'registration.json'))and
            payload['panel']=='7eb7b506e856f0eb104297852eecc62a194ca918de581564b082fc6441e5e029','panel or weight')
    rows=read(folder/'dev.json');score=read(folder/'score.json')
    require(len(rows)==len({r['name']for r in rows})==100 and all(r['name'].startswith('e18-dev-')and
            r['steps']==len(r['commands'])>0 and 0<=r['bumps']<=r['steps']for r in rows)and
            payload['names']==sha(pack(sorted(r['name']for r in rows))),'old dev scope')
    require(score==dict(weights=point['weights'],wins=sum(r['success']for r in rows),steps=sum(r['steps']for r in rows),
            bumps=sum(r['bumps']for r in rows),tape=sha(pack(rows)))and
            body['body']==dict(binding=digest(marker),score=score,rows=rows)and body['sha256']==sha(pack(body['body'])) and
            publication==dict(start=digest(marker),score=digest(folder/'score.json'),ledger=digest(folder/'dev.json'),
                     capsule=digest(folder/'dev-capsule.json')),'old release')
    return dict(log=cert,source=digest(log),marker=token,witness=name(w),owner=digest(w),
                weight=point['weights'],release=publication,published=digest(folder/'dev-published.json'))
def participant(n,meta,plan):
    number,tag,commands,updates=EXPECT[n]
    home=R0/n;root=home/'A';sync=home/'sync/A'
    expected=meta['stages'][:number]
    require(meta['stages'][number]==tag and len(list(tree(home)))=={'96101':141,'96102':148}[n],'prefix')
    require(set(home.iterdir())=={root,home/'registration.json',home/'sync'}and
            set(root.iterdir())=={root/x for x in [*expected,tag,'measurement-ownership']}and
            set(sync.iterdir())=={sync/(x+'.json')for x in expected},'surplus or missing')
    spec=read(home/'registration.json');reg=digest(home/'registration.json')
    require(spec['seed']==int(n)and spec['master']==digest(R0/'registration.json')and spec['ordering']==meta['stages'],'subject')
    parent='RANDOM';records={};work={'commands':0,'updates':0}
    for i,k in enumerate([*expected,tag]):
        if k=='normal1':parent=records['Lambda6']['proof']['key']
        p=root/k;c=read(p/'contract.json')
        require(c['parent']==parent and c['branch']==k and c['registration']==reg and c['unit']=='commands'and
                c['budget']==(65536 if i<5 else 8192),'parent chain '+k)
        if k==tag:
            require(list(p.iterdir())==[p/'contract.json'],'partial block changed')
            break
        gen,=p.glob('gen-*')
        require(set(f.name for f in gen.iterdir())=={'COMMIT','receipt.json','extra.json','state.pt','tape.bin'},'generation')
        m=read(gen/'receipt.json');r=read(gen/'extra.json');proof=signature(m)
        require(m['identity']==c and m['semantic']==sha(pack({l:y for l,y in m.items() if l not in ('state','semantic')}))and
                (gen/'COMMIT').read_text('ascii')==digest(gen/'receipt.json')==sha(pack(m))and
                read(sync/(k+'.json'))==proof and
                all(m[q]==digest(gen/f) for q,f in [('extra','extra.json'),('tape','tape.bin'),('state','state.pt')]),'binding')
        for q in work:
            require(m['end'][q]-c['start'][q]==r[q]>0,'amount')
            work[q]+=r[q]
        require(r['commands']>=c['budget'],'early stop')
        records[k]=dict(path=name(gen),contract=digest(p/'contract.json'),proof=proof,parent=parent,
                       budget=c['budget'],end=m['end'],work={q:r[q]for q in work})
        parent=m['semantic']
    require(work==dict(commands=commands,updates=updates),'workload')
    assignment=low5(n,plan['logs'][n],records['low5']['proof'],meta['dependencies']['owner'],meta['dependencies']['authority'])
    return dict(seed=n,registration=reg,records=records,low5=assignment,work=work,
                pending=dict(tag=tag,contract=digest(root/tag/'contract.json'),initial=c['initial'],parent=parent))
def inventory():
    source=initial();meta=read(BASE/'registration.json');deps=meta['dependencies']
    plan=read(BASE/'logs.json')
    require(digest(BASE/'registration.json')==plan['registered']==REG and digest(BASE/'opening.json')==plan['opening']
            and meta['seeds']==list(EXPECT)and set(plan['logs'])==set(EXPECT),'master')
    for n in EXPECT:
        t=read(BASE/(n+'-start.json'))
        require(t['authorized']==digest(BASE/'logs.json')and t['seed']==n and t['stdout']==plan['logs'][n] and
                t['entry']==digest(X/'lockedseeds112.py'),'prior start')
    people={n:participant(n,meta,plan)for n in EXPECT}
    reg=deps['registered']
    require(sha(pack(reg))=='d2502653d4dda214baabd765f99e563f3933ab90a4e5468de99cc55e52fc9492'and
        len(reg)==356 and {D/k for k in reg if not (D/k).is_relative_to(X)and not k.endswith('.py')}==LIMIT,'registered files')
    files=dict(source)
    def accept(f,h):
        key=name(f)
        require(files.setdefault(key,h)==verify_file(f,h),'duplicate path')
    for role,base in [('registered',D),('code',D),('inputs',X),('earlier',X)]:
        for k,h in deps[role].items():
            f=base/k
            require(f.is_relative_to(base)and f.relative_to(base).as_posix()==k,'noncanonical registered reference')
            accept(f,h)
    accept(ENTRY,digest(ENTRY))
    require(initial()==source and len({name(D/k).lower()for k in files})==len(files),'race or duplicate')
    paths={k:dict(bytes=(D/k).stat().st_size,sha256=h) for k,h in files.items()}
    objects={t['sha256']:t['bytes']for t in paths.values()}
    return dict(driver=digest(ENTRY),registered=REG,root_digest=ORIG,launch_digest=EVENT,snapshot=source,
        subjects=people,files=paths,entries=len(paths),objects=len(objects),bytes=sum(objects.values()),
        registered_inputs=len(reg),scope='Before resuming. Registered dependencies are not a trace of reads. No original exit, final INTENTS45 or transfer proof. Unfinished work beyond the final accepted blocks is unknown.')
def verify_vault(address,mode,copy_sha=None):
    require(mode in ('copy','verify','audit') and verify_file(PLAN,address)==address,'vault phase')
    t=read(PLAN)
    if mode!='audit':require(t==inventory(),'prior changed')
    require(t['driver']==digest(ENTRY)and t['root_digest']==ORIG and t['launch_digest']==EVENT,'reviewed vault')
    if mode=='copy':
        require(set(OUT.iterdir())=={PLAN} and shutil.disk_usage(X).free>t['bytes']+2_000_000_000,'space or previous copy')
        DATA.mkdir()
    else:require(copy_sha and verify_file(OUT/'copied.json',copy_sha),'copy signature')
    safe(DATA)
    seen=set()
    for k,item in t['files'].items():
        h=item['sha256'];src=D/k
        require(verify_file(src,h)==h and re.fullmatch('[a-f0-9]{64}',h),'source drift')
        dest=DATA/h
        if mode=='copy'and h not in seen:
            require(not dest.exists()and save(dest,src.read_bytes())==h,'object write')
        require(verify_file(dest,h)==h and dest.stat().st_nlink==1 and not os.path.samefile(src,dest)
                and item['bytes']==dest.stat().st_size==src.stat().st_size,'object or alias')
        seen.add(h)
    require(set(DATA.iterdir())=={DATA/k for k in seen}and len(seen)==t['objects'],'file count')
    if mode!='audit':require(initial()==t['snapshot'],'prefix changed')
    require(verify_file(PLAN,address)==address,'inventory drift')
    proof=dict(driver=digest(ENTRY),inventory=address,objects=t['objects'],entries=t['entries'],bytes=t['bytes'],
        commands=sum(q['work']['commands']for q in t['subjects'].values()),
        updates=sum(q['work']['updates']for q in t['subjects'].values()),confirmed={n:len(r['records'])for n,r in t['subjects'].items()},
        pending={n:r['pending']['tag']for n,r in t['subjects'].items()},existing_low5=2)
    if mode=='copy':return save(OUT/'copied.json',proof)
    require(sha(pack(proof))==copy_sha,'wrong copy receipt')
    final=dict(copy=copy_sha,receipt=proof)
    if mode=='verify':
        require(not (OUT/'verified.json').exists(),'sealed')
        return save(OUT/'verified.json',final)
    return verify_file(OUT/'verified.json',sha(pack(final)))
def run(mode,*args):
    safe(OUT,False)
    if mode=='plan':
        require(not args and not OUT.exists(),'fresh destination')
        t=inventory();address=save(PLAN,t)
        require(verify_file(PLAN)==address and read(PLAN)==t,'plan drift')
        print(name(PLAN),address,{k:t[k]for k in ('objects','bytes','entries')},flush=True)
    else:
        require(len(args)==(1 if mode=='copy'else 2) and all(re.fullmatch('[a-f0-9]{64}',h) for h in args),'arguments')
        print(name(OUT),mode,verify_vault(args[0],mode,*args[1:]),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
