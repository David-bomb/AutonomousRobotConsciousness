"""H-31 and M-32. Protect registered runs and recorded evidence before any local comparisons."""
from scope112 import *
import cutlist112
HERE=Path(__file__);BASE=X/'checks/anchor-source'/digest(HERE)[:10]
parents=['siblings','roads/decision']
def files():
    paths=set([HERE,X/'scope112.py',X/'cutlist112.py',X/'gradchoice112.py',X/'decisioncheck112.py',X/'fitgroups112.py',X/'early/registration.json'])
    runs={}
    for folder in parents:
        loc=X/folder;r=read(loc/'registration.json');require(read(loc/'verified.json')['registration']==digest(loc/'registration.json'),'run')
        for k,h in r['source'].items():
            f=D/k;require(permitted(f)and not cutlist112.forbidden(f)and digest(f)==h,'registration '+k);paths.add(f)
        paths.update([loc/'registration.json',loc/'verified.json'])
        spec=r['spec'];chosen=[n for n in spec['order'] if ('retry-anchor-' in n or '-decision-'in n)]
        require(len(chosen)==2,'scope')
        for n in chosen:
            cfg=spec['programs'if folder=='siblings'else 'registered'][n]
            runs[n]=[]
            for c in cfg:
                tag=n+'-'+str(c['budget'])
                receipts=[]
                for arm in 'AB':
                    paths.add(loc/'sync'/arm/(tag+'.json'))
                    d=loc/arm/tag
                    require(len(list(d.glob('gen-*/COMMIT')))==1,'ambiguous copy')
                    paths.update(f for f in d.rglob('*')if f.is_file())
                    paths.update((loc/arm/'selection').glob(tag+'.json'))
                    receipts.append(read(loc/'sync'/arm/(tag+'.json')))
                require(receipts[0]==receipts[1],'unpaired')
                ct=read(loc/'A'/tag/'contract.json')
                runs[n].append(dict(mark=tag,settings=c,seed=ct['seed'],budget=ct['budget'],parent=ct['parent'],proof=receipts[0]))
    for arm in 'AB':
        paths.add(X/'early/sync'/arm/'B12.json')
        paths.update(f for f in (X/'early'/arm/'B12').rglob('*')if f.is_file())
        for part in ('calibration','layout'):
            home=X/part
            paths.update([home/'registration.json',home/'verified.json',home/arm/'data.z',home/arm/'done.json'])
    return sorted(paths),runs
def check(mode):
    require(mode in ('before','check'),'command')
    inputs,runs=files()
    items={};sz=0
    for p in inputs:
        require(p.is_file()and p.resolve()==p and permitted(p)and not cutlist112.forbidden(p),'copy '+str(p))
        h=digest(p);target=BASE/'files'/h
        if mode=='before' and not target.exists():save(target,p.read_bytes())
        require(h==digest(target)==digest(p),'input changed')
        sz+=p.stat().st_size;items[name(p)]=dict(bytes=p.stat().st_size,sha256=h)
    result=dict(files=items,experiments=runs,bytes=sz,schema='path -> sha256 -> files/<sha256>, originals unchanged, no compression',code=digest(HERE))
    proof=BASE/'manifest.json'
    if mode=='before':save(proof,result)
    require(read(proof)==result,'inventory')
    print(name(proof),len(items),sz,digest(proof),len(runs))
if __name__=='__main__':check(sys.argv[1])
