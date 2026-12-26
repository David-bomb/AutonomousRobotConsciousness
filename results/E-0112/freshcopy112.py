"""Supplementary, uncompressed copies of the newly generated main states before conditional comparisons.
The archive of original models is separate. Only canonical run directories named below can be traversed.
"""
from scope112 import *
import cutlist112
import shutil
ENTRY=Path(__file__);BASE=X/'checks/fresh-states'/digest(ENTRY)[:10];DATA=BASE/'files'
CHAIN=X/'checks/live-chain'/digest(X/'chainbook112.py')[:10]
ACTORS='early head cross/A11 cross/W1 online/A11 online/W1 preparations/goal-count-all-extra providers/goal-count-all-extra students/H29 students/H33 students/S37 students/S38 teachers/first teachers/second'.split()
PREP='layout inventory native-rotation corners'.split()
LATE='R39 L38 R40 D43 R43 W44 R44 W45 R45 T46 R46 A47 R47 S47 R48 W48 N49 RN49 U46 E50 M1'.split()
MORE=['new-margin','new-start46','fresh-service']+['fresh-panels/'+k for k in ('T46','A47','S47','W48','E50')]+[g+'/'+k for k in ('A47','S47','W48')for g in ('encoded','fresh-forks')]
SCOPE={'S38':ACTORS+PREP,'M1':['late/'+k for k in LATE]+MORE}
ORIGINAL='E-0018/data/dev.jsonl E-0093/data/train.jsonl E-0095/data/manifest.json E-0095/data/train.jsonl E-0096/train.jsonl E-0099/train.json E-0100/training-bank.json E-0103/service-skills-v1/train.json E-0103/skillorder48/registration.json E-0109/archive-v1/manifest.json'.split()
def safe(p):
    require(p.is_relative_to(D)and '..'not in p.parts and permitted(p)and not cutlist112.forbidden(p),'scope '+str(p))
    require(p.is_relative_to(X) or p.suffix=='.py' or p in {R/k for k in ORIGINAL},'data scope '+name(p))
    require(not p.is_symlink() and (not hasattr(p,'is_junction') or not p.is_junction())and p.resolve(strict=True)==p,'link '+name(p))
def add(f,items,expected=None):
    if f in items:
        if expected:require(items[f]['sha256']==expected,'duplicate binding '+name(f))
        return
    safe(f);require(f.is_file()and f.suffix not in ('.part','.tmp'),'incomplete input '+name(f))
    h=digest(f);require(not expected or expected==h,'changed code or input '+name(f))
    items[f]=dict(sha256=h,bytes=f.stat().st_size)
def files(folder,items):
    safe(folder)
    for p in sorted(folder.iterdir()):
        if p.is_dir():files(p,items)
        else:add(p,items)
def ledger(level):
    book=CHAIN/(level+'.json');graph=read(book)
    require(graph['through']==level and ('M1' in graph['actors'])==(level=='M1'),'chain end')
    items={};roots={k.removeprefix('results/E-0112/'):v for k,v in graph['sources'].items()}
    targets=SCOPE[level]
    require(set(roots)==set(ACTORS+(['late/'+k for k in LATE]if level=='M1'else [])),'actor folders')
    for f in (book,ENTRY,X/'scope112.py',Path(cutlist112.__file__),X/'chainbook112.py',A/'seal.json',X/'archive-supplement/seal.json'):
        add(f,items)
    if level=='M1':
        for f in (BASE/'S38.json',X/'late/M1/durable.json',X/'late/terminal.json',X/'checks/suffix-declarations'/digest(X/'turnquota112.py')[:10]/'late/M1/verified.json'):add(f,items)
    for k in targets:
        p=X/k;reg=p/'registration.json';proof=p/'verified.json';safe(p)
        if k in roots:
            add(reg,items,roots[k]['registration']);add(proof,items,roots[k]['terminal'])
        f=read(reg)
        if k!='early':
            require(read(proof)['registration']==digest(reg),'seal '+k)
        src={**f['code'],**f['data']}if k=='early'else f['source']
        for n,h in src.items():
            path=D/n
            require(name(path)==n,'noncanonical '+n)
            add(path,items,h)
        files(p,items)
    for k,q in graph['actors'].items():
        if k=='B00'or q['home']not in targets:continue
        for arm,b in q['signatures'].items():
            m=D/b['marker']
            require(arm in ('A','B') and m.is_relative_to(X/q['home']/arm/q['tag'])and m in items,'missing actor '+k)
            for path,h in [('state.pt',b['state_bytes']),('receipt.json',b['receipt'])]:
                require(items[m.parent/path]['sha256']==h,'generation '+k)
    return dict(graph=digest(book),level=level,subjects=targets,files={name(p):info for p,info in sorted(items.items())},
        boundary='Direct policy parents, signed inputs, programs, states, logs, two lanes. Independent ancillary experiments and upstream candidate search tapes retain separate evidence.')
def check(level,mode):
    reg=BASE/(level+'.json');doc=ledger(level);paths=doc['files']
    unique={o['sha256']:o['bytes']for o in paths.values()}
    doc.update(count=len(paths),size=sum(o['bytes']for o in paths.values()),objects=len(unique),stored=sum(unique.values()),states=sum(n.endswith('/state.pt')for n in paths))
    need=sum(z for k,z in unique.items()if not (DATA/k).is_file())
    print(level,{k:v for k,v in doc.items()if isinstance(v,int)},'to copy',need,flush=True)
    if mode=='size':return
    if mode=='before' and not reg.exists():
        require(shutil.disk_usage(X).free>need+2**30,'insufficient space')
    seen=set()
    for path,z in paths.items():
        key=z['sha256'];target=DATA/key
        if key in seen:continue
        if mode=='before'and not target.exists():
            blob=(D/path).read_bytes()
            require(sha(blob)==key,'changed during copy')
            save(target,blob)
        require(not target.is_symlink()and not os.path.samefile(D/path,target)and digest(target)==key and target.stat().st_size==z['bytes'],'copy '+path)
        seen.add(key)
    require(len(seen)==doc['objects']and ledger(level)['files']==paths,'postcheck')
    if mode=='before':save(reg,doc)
    require(read(reg)==doc,'snapshot changed')
    print(name(reg),digest(reg))
if __name__=='__main__':
    level,mode=sys.argv[1:]
    require(level in SCOPE and mode in ('size','before','after'),'level action')
    check(level,mode)
