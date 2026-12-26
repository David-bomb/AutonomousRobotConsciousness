"""Construct r020 from approved source bytes only. Called once from the laboratory root."""
from pathlib import Path
import hashlib, json, os, re, sys

V=Path(__file__).resolve().parent
J=V.parent
D=J.parents[1]
C=D/'results/E-0118/control'
SOURCE='9f98c8573d2de9fb18523d6d3f53b7a4f59a3f94aadcf743af621c9cfaebf0c5'
LOADER='0cb182f23d2fe33f3e446c7dc99468d8e12e749b652d644c7ebefbf72bddc8ed'

def check(ok,why):
    if not ok:
        raise ValueError(why)

def clean(p):
    check(p.resolve()==p and p.is_relative_to(D) and
          not any(q.is_junction() or q.is_symlink() for q in (p,*p.parents)),p)
    return p

def read(p):
    check(clean(p).is_file() and p.stat().st_nlink==1,p)
    return p.read_bytes()

def put(p,b):
    clean(p).parent.mkdir(exist_ok=True,parents=True)
    with p.open('xb') as f:
        check(f.write(b)==len(b),'write')
        f.flush()
        os.fsync(f.fileno())
    check(read(p)==b,p)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def encode(x):
    return (json.dumps(x,indent=2,ensure_ascii=False)+'\n').encode()

def main(plan,template):
    check(J==D/'results/E-0119' and V==J/'control','wrong root')
    src=clean(C/'frozen/r020')
    dst=clean(V/'frozen/r020')
    check(not os.path.lexists(dst) and not os.path.lexists(V/'from_frozen.py'),'not fresh')
    check(sha(read(D/'docs/tasks/T-0004-v6.md'))==plan,'unregistered plan')
    raw=read(src/'pin.json')
    check(sha(raw)==SOURCE,'source manifest')
    pin=json.loads(raw)
    check(pin['rev']=='r020','source version')
    deploy=read(C/'from_frozen.py')
    check(sha(deploy)==LOADER,'deployment source')
    files={}
    for n,h in pin['files'].items():
        check(re.fullmatch(r'(?:maze/)?[a-z0-9_]+\.(?:json|py)',n),n)
        if n=='recipe.json':
            continue
        b=read(src/n)
        check(sha(b)==h,n)
        files[n]=b
    tmpl=read(V/'recipe-template.json')
    check(sha(tmpl)==template,'recipe template')
    recipe=json.loads(tmpl)
    check(recipe['plan']=='PLAN_SHA' and recipe['study']=='E-0119','template')
    recipe['plan']=plan
    files['recipe.json']=encode(recipe)
    def replace(name,old,new,count=1):
        b=files[name]
        check(b.count(old.encode())==count,'replacement '+old)
        files[name]=b.replace(old.encode(),new.encode())
    replace('scope113.py','E-0118','E-0119',2)
    replace('launch.py','E-0118','E-0119')
    # Inventory paths are relative to the unchanged v3 tree.
    check(sha(read(V/'v3-SHA256SUMS'))=='8322365c35a36bfd448e31f3fd43be50e5971628c26f354068664084845ce1ce','v3 inventory')
    check(recipe['root_seed']==96203 and recipe['budget']['max_scheduled']==562108,'registration')
    for n,b in files.items():
        if n.endswith('.py'):
            compile(b,n,'exec')
    base=json.loads(files['base.json'])
    check(sha(files['base.json'])==recipe['base'] and
          all(sha(files[k])==v[1] for k,v in base['files'].items()) and
          sha(files['partition.py'])==base['partition.py'][2],'base files')
    target={'rev':'r020','files':{n:sha(b) for n,b in sorted(files.items())},
            'builder':sha(read(Path(__file__).resolve())),'origin':SOURCE,'plan':plan,'template':template}
    out=encode(target)
    dst.mkdir(parents=True,exist_ok=False)
    for n,b in files.items():
        put(dst/n,b)
    put(V/'from_frozen.py',deploy)
    put(dst/'pin.json',out)
    print(sha(out),len(files),sha(files['recipe.json']),sha(deploy))
if __name__=='__main__':
    main(*sys.argv[1:])
