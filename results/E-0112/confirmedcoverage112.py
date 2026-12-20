"""M-55/M-63. Verified analysis of precisely delimited prior publications.
No policy, historical CLI, evaluation or learning. Staged deployment: sign the inventory before decoding.
"""
from scope112 import *
import cutlist112,confirmedstates112 as new
from collections import Counter
import ast,types,copy
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/confirmed-coverage'/digest(ENTRY)[:10]
CONTROL={
    "checks/usable/982489ed78/observed/253aed417bbf.json": "253aed417bbf40e2c67b1b24d732a24b4c55f9b08fbe7210cc167a72be46983e",
    "checks/dispersion-cost/437a50fdb1/verified.json": "3f0a3b3111fff8ccfea6443eaa87517ac5b893605c418616ec87e0b4f373cbca",
    "checks/issued/44b735614e/head/verified.json": "d1cf03169d81d0a8ea0a1fe68a3cb670c0cf55c7e5c33ab97f795c479d6a1379",
    "checks/anchor-step/e1371a23f4/registration.json": "65ca15dfd399f512bb50d1bad4350e4034e5e7b32812196d3615718c98465f26",
    "checks/anchor-step/e1371a23f4/verified.json": "35afe1adeee1ac4d675189023947e2686847653a7da4559bcbb8cdaa59ea126b",
    "checks/early-clocks/397d11a135/original.json": "b1531b68ec4cb9931db2edf7a1cc95d213f65029d9f86e3c61bd277406087154",
    "checks/confirmed-controls/b72fa9e0ac/verified.json": "ab618773f814a8ff456fc7ee9b3e0c3a7069e710493c5e7d427a827e8afe3126",
    "sources112.py": "653811fe6e7ff103992f73f8d95ebaa8c6cdaca0764125323e1b580ff7ffb9b0",
    "early112.py": "cc3a3c888bd52fb028c7ceaaeae1bcf2b4f85a75927d107dab50d27705168823",
    "confirmedchecks112.py": "b72fa9e0acfd3df1857d1976906872f0e7de0d56257fca3d1eba9c38c7941c61",
    "confirmedstates112.py": "a2f2de002a1f3555dc6144ffe5295fe2565102e06cfb0fc73002ceee77e95e21",
    "seedload112.py": "fc3fe852e80f1e0a5be58edfcc085262c7fe604b83dd19cda1669ae1cfcd801d",
    "early/registration.json": "04a1505634fb5926c813918ebf52c359c9b2fbce0e84f2cb4206c2b74c751557",
    "head/registration.json": "7718f53da8130e9c0781d828bf395f8ad42ed1b4909a029ee911ab2699bb86e3",
    "ppo/registration.json": "b163184ef6a35cf564fca9269eb79c5a254f6aea03972f011bc5d7bfacab0d4e",
    "siblings/registration.json": "dd4562af2c02e07d5e9efaaa6d68be5eb1a60ca99668fc51a788e1d5404fb95d",
    "checks/dispersion/fcd9cbfbda/local/registration.json": "50816f7101afa59e15ca2efa2bb694167b4196af6fcdecd4a6541f3d9a5d5ed9",
    "checks/dispersion/fcd9cbfbda/local/frozen.json": "8672cbb205e590c883dc4b86b028a2887db62af84712161ae49498a339d92b6e"
}
INDEX=["checks/usable/982489ed78/observed/253aed417bbf.json","checks/dispersion-cost/437a50fdb1/verified.json","checks/issued/44b735614e/head/verified.json","checks/anchor-step/e1371a23f4/registration.json","checks/anchor-step/e1371a23f4/verified.json","checks/early-clocks/397d11a135/original.json","checks/confirmed-controls/b72fa9e0ac/verified.json"]
PLAN=BASE/'inventory.json';FINAL=BASE/'verified.json';SYN=BASE/'faults.json'
def inp(i):return read(X/INDEX[i])
def verify_control():
    require(all(new.file(X/k)==v for k,v in CONTROL.items()),'control inputs')
    meta=inp(2)
    require(meta['validator']==digest(X/'proofsources112.py')and meta['registration']==digest(X/'head/registration.json'),'head')
    files={}
    for k,h in meta['reports'].items():
        require(re.fullmatch('grpo-g4-grpo-s95002-[a-z0-9-]+',k),'reference')
        p=(X/INDEX[2]).parent/(k+'.json')
        require(new.file(p)==h,'head refinement')
        files[name(p)]=h
    return dict(control=CONTROL,details=files,source=new.fixed(),tool=digest(ENTRY))
def put(p,b):
    require(p.is_relative_to(BASE)and '..'not in p.parts,'output')
    p.parent.mkdir(parents=True,exist_ok=True)
    require(new.canonical(p.parent)==p.parent,'unsafe destination')
    with p.open('xb')as f:
        require(f.write(b)==len(b),'short write')
        f.flush();os.fsync(f.fileno())
    require(new.file(p)==sha(b),'output')
    return sha(b)
def match(folder,tag):
    a,b=[folder/'sync'/arm/(tag+'.json')for arm in 'AB']
    require(new.file(a)==new.file(b),'unequal or missing sync')
    return read(a)
def paired_targets():
    prior=inp(0);heads=inp(2);old=inp(4);clocks=inp(5)
    require(old['registration']==CONTROL[INDEX[3]]and set(old['runs'])==set(inp(3)['spec']['names']),'anchor branches')
    expected={};previous={}
    def add(source,tag,parent,budget):
        token=source+'/'+tag
        require(token not in expected and re.fullmatch('[A-Za-z0-9_-]+',tag)and
            type(budget)is int and budget>0,'unregistered branch')
        sign=match(X/source,tag)
        require(set(sign)=={'key','weights','parts','tape','extra'},'incomplete sync')
        expected[token]=dict(parent=parent,budget=budget,receipt=sign)
        return sign['key']
    for src in ('early','ppo','head'):
        d=prior[src];root=X/src
        require(d['reg']==new.file(root/'registration.json'),'prior list')
        for v in d['entries']:
            key=(src,v['arm'],v['stage'])
            require(key not in previous and v['arm']in 'AB','double-counted')
            previous[key]=v
    for src in ('early','ppo'):
        root=X/src;d=read(root/'registration.json')
        tags=d['ordering']if src=='early'else d['tags']
        require(len(tags)==len(set(tags))==(42 if src=='early'else 15),'ordering')
        init='RANDOM'if src=='early'else d['parent']
        if src=='ppo':require(init==expected['early/Lambda6']['receipt']['key'],'PPO start')
        progress=init
        for i,k in enumerate(tags):
            if k=='elect':
                chosen=match(root,k)['chosen']
                require(chosen in ('normal','low'),'choice')
                progress=expected[src+'/'+chosen+'5']['receipt']['key']
            elif k=='B00':
                fresh=match(root,k)
                require(fresh['teacher']==progress and all(read(root/a/'B00.json')==fresh for a in 'AB'),'student')
                progress=new.file(root/'A/B00.json')
                require(progress==new.file(root/'B/B00.json'),'initial student')
            else:
                if k in ('low1','normal1'):progress=expected['early/Lambda6']['receipt']['key']
                budget=(65536 if i<5 else 8192)if src=='early'else d['budget']
                progress=add(src,k,progress,budget)
                for side in 'AB':
                    require(previous[src,side,k]['key']==progress,'prior receipt')
                    if src=='early':
                        item=clocks['subjects'][side]['records'][k]['components']
                        require(item['semantic']==progress and expected[src+'/'+k]['parent']==item['parent'],'earlier clocks')
    for src in ('head','siblings'):
        root=X/src;d=read(root/'registration.json')['spec']
        selected=set(heads['reports']if src=='head'else old['runs'])
        require((set(d['programs'])==selected if src=='head'else selected<=set(d['programs'])),'scope')
        for k in sorted(selected):
            program=d['programs'][k]
            if src=='head':
                cases=read((X/INDEX[2]).parent/(k+'.json'))['registered']
                require(len(cases)==len(program)==len({p['budget']for p in program}),'budgets')
            else:program=program[:1]
            parent=d['basis']['parents'][program[0]['origin']][0]
            require(parent==expected['early/B12']['receipt']['key'],'start')
            for plan in program:
                size=plan['budget'];tag=k+'-'+str(size)
                before=parent;parent=add(src,tag,before,size)
                if src=='head':
                    require(cases[str(size)]['receipt']==expected[src+'/'+tag]['receipt'],'later receipt')
                else:
                    a=old['runs'][k]['old']
                    require(a['registered']==parent and a['parent']==before and size==65536,'first anchor')
    counts=Counter(k.split('/')[0] for k in expected)
    require(counts==dict(early=40,ppo=14,head=36,siblings=2)and len(previous)==152,'scope')
    for (src,side,k),v in previous.items():
        require(expected[src+'/'+k]['receipt']['key']==v['key'],'entry overlap')
    # Both sides must carry every registered tag, even when both were missing from a former intersection.
    for src in counts:
        for side in 'AB':
            here={p.stem for p in (X/src/'sync'/side).glob('*.json')}
            wanted={v.split('/')[1]for v in expected if v.startswith(src+'/')}
            if src!='siblings':
                ignore={'early':{'B00','elect'},'ppo':{'elect'},'head':{'grpo-g4-grpo-s95002-retry-16-groups-131072-dev'}}[src]
                require(here==wanted|ignore,'incomplete sync list '+src+'/'+side)
            else:require(wanted<=here,'missing anchor')
    return expected,previous
def inventory():
    seals=verify_control()
    paired,prior=paired_targets()
    bindings={};observed=Counter()
    for token,target in sorted(paired.items()):
        src,k=token.split('/')
        for side in 'AB':
            root=X/src/side/k;c=read(root/'contract.json')
            require(c['parent']==target['parent'] and c['budget']==target['budget']and c['branch']==k and
                    c['registration']==new.file(X/src/'registration.json'),'different contract')
            bindings[name(root)]=dict(source=src,side=side,stage=k,registered=target,
                sync=new.file(X/src/'sync'/side/(k+'.json')),files=new.snapshot(root))
            observed[src]+=1
    published=inp(1)
    require(published['entry']==new.file(new.cost.ENTRY)and published['frozen']==new.file(new.LOCAL/'frozen.json')and
            published['preregistration']==new.file(new.LOCAL/'registration.json'),'local inputs')
    for arm in ('archive','rebuilt'):
        require(set(map(int,published['subjects'][arm]))=={95002,*range(96001,96021)},'42 subjects')
        for n in (95002,*range(96001,96021)):
            home=new.LOCAL/arm/str(n);path=home/'independent'/new.TAG
            bindings[name(path)]=dict(source='local',side=arm,stage=n,files=new.snapshot(path),
                        binding={f:new.file(home/f)for f in ('registration.json','receipt.json','frozen.json')})
            observed['local']+=1
    require(len(bindings)==sum(observed.values())==226 and verify_control()==seals,'missing files')
    return dict(sources=seals,bindings=bindings,counts=dict(observed),earlier=len(prior),extension=28)
def enrolled(h):
    require(new.file(PLAN)==h and re.fullmatch('[0-9a-f]{64}',h)and read(PLAN)==inventory(),'unknown inventory')
    return read(PLAN)
def analyze(h):
    inv=enrolled(h)
    expected,prior=paired_targets()
    local=inp(1);clock=inp(5);anchor=inp(4)
    notices={};results={};signs={};summaries=Counter()
    for n,v in sorted(inv['bindings'].items()):
        path=D/n;src=v['source'];arm=v['side'];k=v['stage']
        if src=='local':
            claim,objects,gen=new.participant(new.LOCAL,arm,k)
            actual=local['subjects'][arm][str(k)];m=objects[0]
            require(actual['release']==claim['files']['receipt.json']and actual['final']==claim['weights'] and
                    all(actual[t]==m['end'][t]for t in ('commands','updates','groups')),'local result')
            if not claim['refused']:
                row=new.cost.analyze(arm,k,local['preregistration'],read(new.LOCAL/'registration.json')['spec'],read(new.LOCAL/'frozen.json'))
                require(pack(row)==pack(actual),'workload')
                summaries['local_metrics']+=1
        else:
            target=v['registered'];offset=src+'/'+k
            claim,objects,gen=new.paired(X/src,arm,k,parent=target['parent'],budget=target['budget'])
            m,_,tape,extra=objects
            sign=new.sealed.receipt(m)
            ack=dict(seal=sign,ledger=sha(tape),end=m['end'])
            require(sign==target['receipt'] and signs.setdefault(offset,ack)==ack,'paired contents')
            if (src,arm,k)in prior:
                rec=prior[src,arm,k]
                require(rec['accepted']==[gen.name] and rec['file_hash']==m['state']and
                        rec['key']==m['semantic']and rec['rejected']==claim['refused'],'prior published check')
                summaries['earlier']+=1
            if src=='early':
                r=clock['subjects'][arm]['records'][k]['components']
                require(r['receipt']==claim['files']['receipt.json']and r['adam']==m['parts']['adam'] and
                        r['updates']==m['end']['updates'] and r['network']==m['weights']and r['sync']==v['sync'],'early clocks')
                summaries['early_clocks']+=1
            if src in ('siblings','head'):
                base,limit=k.rsplit('-',1)
                require(m['identity']['config']==next(t for t in read(X/src/'registration.json')['spec']['programs'][base]if
                        t['budget']==int(limit)),'parameters')
                if src=='siblings':
                    sample=anchor['runs'][base]['old']
                    require(extra['probe']==sample['first'] and sha(pack(json.loads(tape.splitlines()[0])['rides']))==sample['group'],'probe or rides')
                else:
                    report=read((X/INDEX[2]).parent/(base+'.json'))['registered'][limit]
                    require(report['actual']==m['end'],'head counts')
                summaries[src]+=1
        require(gen.parent==path,'selection changed')
        if claim['refused']:notices[n]=claim['refused']
        results[n]=claim
    require(len(signs)==92 and summaries==dict(local_metrics=42,earlier=152,early_clocks=80,siblings=4,head=72),'incomplete')
    require(inv==enrolled(h),'after')
    return dict(inventory=h,counts=inv['counts'],checks=dict(summaries),records=results,rejected=notices,
          scope='Only registered inputs in the signed publications. Counts of checks overlap. No inference about unrecorded openings.')
def extract(mod,symbol,context):
    p=X/(mod+'112.py')
    require(new.file(p)==new.REFS[p.name],'legacy code')
    a,=[s for s in ast.parse(p.read_text(encoding='utf-8-sig')).body if isinstance(s,ast.FunctionDef)and s.name==symbol]
    env=dict(require=require,read=read,digest=digest,name=name,pack=pack,sha=sha,json=json,zlib=new.zlib,X=X,**context)
    exec(compile(ast.Module([a],type_ignores=[]),name(p),'exec'),env)
    return env[symbol]
def copy_fixture(folder,arm,tag,case,first,other=None):
    target=BASE/'copies'/folder.name/case
    src=folder/arm/tag
    dst=target/arm/tag
    if not(target/'registration.json').exists():put(target/'registration.json',(folder/'registration.json').read_bytes())
    doc=folder/'sync'/arm/(tag+'.json')
    put(target/'sync'/arm/doc.name,doc.read_bytes())
    put(dst/'contract.json',(src/'contract.json').read_bytes())
    files={f:(first/f).read_bytes() for f in new.FILES}
    if arm=='A':
        if case in ('stale','partial'):
            put(dst/'gen-first/extra.json',pack(dict(other=True)))
            if case=='stale':put(dst/'gen-first/COMMIT',b'0'*64)
        if case=='body':
            require(other is not None,'other required')
            files['state.pt']=(other/'state.pt').read_bytes()
            meta=json.loads(files['receipt.json']);meta['state']=sha(files['state.pt'])
            files['receipt.json']=pack(meta);files['COMMIT']=sha(files['receipt.json']).encode()
        if case=='different':
            altered=dict(files)
            altered['extra.json']=pack(dict(another=True))
            m=json.loads(altered['receipt.json']);m['extra']=sha(altered['extra.json'])
            m['semantic']=sha(pack({k:v for k,v in m.items()if k not in ('state','semantic')}))
            altered['receipt.json']=pack(m);altered['COMMIT']=sha(altered['receipt.json']).encode()
            for f,b in sorted(altered.items(),key=lambda z:z[0]=='COMMIT'):put(dst/'gen-first'/f,b)
    for f,b in sorted(files.items(),key=lambda z:z[0]=='COMMIT'):put(dst/'gen-second'/f,b)
    return target
def test(fun):
    try:r=fun()
    except (ValueError,TypeError,KeyError,OSError)as ex:return dict(ok=False,why=type(ex).__name__+': '+str(ex).replace(str(BASE),'...')[:140])
    return dict(ok=True,key=r)
def examples(h,f):
    require(new.file(FINAL)==f and read(FINAL)['inventory']==h,'prior published verification')
    inv=enrolled(h);records=read(FINAL)['records']
    def good(root):
        gen=D/records[name(root)]['folder']
        require(gen.parent==root and new.snapshot(root)==inv['bindings'][name(root)]['files'],'source')
        return gen
    def select(folder,tag):
        item=inv['bindings'][name(X/folder.parent.name/'A'/tag)]['registered']
        return new.paired(folder,'A',tag,parent=item['parent'],budget=item['budget'])[0]['key']
    early={};anchors={}
    for case in ('clean','partial','stale'):
        v=copy_fixture(X/'early','A','S1',case,good(X/'early/A/S1'))
        legacy=extract('earlyclocks','state',dict(TAGS=['S1'],s=types.SimpleNamespace(ROOT=v,load=new.sealed.storage.load)))
        original=test(lambda:legacy(v,'A','S1')[1]['semantic'])
        fixed=test(lambda:select(v,'S1'))
        require(original['ok']==(case!='stale')and fixed['ok']and fixed['key']==records[name(X/'early/A/S1')]['key'],'early fixture')
        early[case]=dict(legacy=original,corrected=fixed)
    a,b=inp(3)['spec']['names']
    tag=a+'-65536';other=b+'-65536';root=X/'siblings'
    read_pair=extract('reissue','paired_read',{})
    original_glob=Path.glob
    for case in ('clean','partial','stale','body','different'):
        for arm in 'AB':
            v=copy_fixture(root,arm,tag,case,good(root/arm/tag),good(root/arm/other))
        target=v/'A'/tag
        legacy=extract('anchorstep','tape',dict(paired_read=read_pair,s=types.SimpleNamespace(SIB=v,tag=lambda k,n:k+'-'+str(n))))
        orders={}
        for rev in (False,True):
            def ordered(path,pattern,*args,**kw):
                result=original_glob(path,pattern,*args,**kw)
                if path==target and pattern=='gen-*/extra.json':
                    return iter(sorted(result,reverse=rev))
                return result
            with patch.object(Path,'glob',ordered):
                p=test(lambda:legacy(a,65536)[0]['semantic'])
                q=test(lambda:select(v,tag))
            require(p['ok']==(rev or case in ('clean','body'))and q['ok']==(case in ('clean','partial','stale')),'anchor outcome '+case)
            for rec in (p,q):
                if rec['ok']:require(rec['key']==records[name(root/'A'/tag)]['key'],'other anchor key')
            orders['reverse'if rev else'first']=dict(legacy=p,corrected=q)
        anchors[case]=orders
    require(inv==enrolled(h)and new.file(FINAL)==f,'input drift')
    return dict(inventory=h,verified=f,early=early,anchors=anchors,
                scope='Exact functions extracted from signed source. Single early reader and paired anchor on local copies. Deliberately ordered glob. No optimization.')
def main(args):
    new.sealed.storage.torch.set_num_threads(1)
    if args==['list']:
        require(not BASE.exists(),'already addressed')
        p=PLAN;doc=inventory()
    elif len(args)==2 and args[0]=='verify':
        require(not FINAL.exists(),'already measured')
        p=FINAL;doc=analyze(args[1])
    elif len(args)==3 and args[0]=='examples':
        require(not SYN.exists()and not(BASE/'copies').exists(),'already copied')
        p=SYN;doc=examples(*args[1:])
    else:raise ValueError('bad mode')
    print(name(p),put(p,pack(doc)),flush=True)
if __name__=='__main__':main(sys.argv[1:])
