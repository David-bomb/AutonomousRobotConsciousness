"""Source-only incremental freeze. No imports from previous experiments."""
import hashlib
import json
import re
import sys
import os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build020 import check, clean, read, put, sha, encode, V, D, C, J

def path(base, name):
    check(re.fullmatch(r'(?:maze/)?[a-z0-9_]+\.(?:json|py)',name),name)
    return clean(base/name)

def sources(folder,rev,h):
    check(re.fullmatch('r[0-9]{3}',rev),rev)
    d=clean(folder/'frozen'/rev)
    raw=read(d/'pin.json')
    check(sha(raw)==h,'pin')
    info=json.loads(raw)
    check(info['rev']==rev,'revision')
    result={}
    for n,h in info['files'].items():
        if folder==C and n=='recipe.json':
            continue
        b=read(path(d,n))
        check(sha(b)==h,n)
        result[n]=b
    return result

def main(rev,spec):
    check(J==D/'results/E-0119' and C==D/'results/E-0118/control','root')
    check(re.fullmatch('r[0-9]{3}',rev),rev)
    raw=read(V/'changes'/(rev+'.json'))
    check(sha(raw)==spec,'changes')
    cfg=json.loads(raw)
    check(cfg['revision']==rev and int(cfg['prior'][0][1:])<int(rev[1:]),'order')
    dest=clean(V/'frozen'/rev)
    check(not os.path.lexists(dest),'used')
    before=sources(V,*cfg['prior'])
    files=before.copy()
    if 'base' in cfg:
        check(cfg['base'][0]==rev and rev in ('r021','r022'),'source only')
        origin=sources(C,*cfg['base'])
        for n,b in origin.items():
            if n not in before or n=='launch.py' or (n=='measure.py' and cfg['base'][0]=='r021'):
                files[n]=b
    for name,h in cfg.get('new',{}).items():
        b=read(path(V/'changes'/rev,name))
        check(sha(b)==h,name)
        files[name]=b
    for name,old,new,count in cfg.get('replace',[]):
        check(count>0 and files[name].count(old.encode())==count,'replacement '+name+' '+old)
        files[name]=files[name].replace(old.encode(),new.encode())
    for n,b in files.items():
        if n.endswith('.py'):
            compile(b,n,'exec')
    check(files['base.json']==before['base.json'] and files['recipe.json']==before['recipe.json'],'plan')
    bs=json.loads(files['base.json'])
    check(all(sha(files[k])==v[1] for k,v in bs['files'].items()) and
          sha(files['partition.py'])==bs['partition.py'][2],'core')
    changes=sorted(n for n,v in files.items() if before.get(n)!=v)
    check(changes==sorted(cfg['touched']),str(changes))
    target={'rev':rev,'files':{n:sha(b) for n,b in sorted(files.items())},'changes':spec,
            'builder':sha(read(Path(__file__).resolve())),'origin':cfg['prior'][1],
            'bootstrap':sha(read(V/'build020.py')),'plan':json.loads(files['recipe.json'])['plan']}
    out=encode(target)
    dest.mkdir(parents=True,exist_ok=False)
    for n,b in files.items():
        put(path(dest,n),b)
    put(dest/'pin.json',out)
    print(sha(out),len(files),changes)
if __name__=='__main__':
    main(*sys.argv[1:])
