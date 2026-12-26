"""H-02. Preserve an interrupted offline job byte for byte before resuming.
Select only matched complete generations through the existing authenticated reader.
"""
from scope112 import *
import bridge112 as check
HERE=Path(__file__);BASE=X/'checks/offline-interruption'/digest(HERE)[:10]
def run(mode,label,key):
    require(mode in ('before','after') and all(x.replace('-','').isalnum() for x in (key,label)),'key')
    root=X/'preparations'/key;dest=BASE/label
    q=root/'registration.json';reg=digest(q);plan=read(q)
    if mode=='before':
        require(not (root/'STOP').exists() and not (root/'verified.json').exists(),'open job')
        seen={}
        for path in sorted(root.rglob('*')):
            if path.is_file():
                rel=path.relative_to(root).as_posix()
                sig=save(dest/'original'/rel,path.read_bytes());require(digest(path)==sig,'copy')
                seen[rel]=sig
        save(dest/'files.json',seen)
    else:seen=read(dest/'files.json')
    require(all(digest(root/p)==h==digest(dest/'original'/p)for p,h in seen.items()),'stale or changed')
    require(all(digest(D/p)==v for p,v in plan['source'].items()),'source change')
    matches={};previous=None;budget=0;pending=[]
    for n in plan['spec']['sites']:
        tag=key+'-'+str(n)
        if not (root/'A'/tag).exists():break
        args=read(root/'A'/tag/'contract.json')
        require(args==read(root/'B'/tag/'contract.json')and args['registration']==reg and args['start_step']==budget,'contract')
        if previous:require(args['initial']==previous['state']and args['parent']==previous['key'],'continuation')
        if not (root/'sync/A'/(tag+'.json')).is_file():
            require(not (root/'sync/B'/(tag+'.json')).is_file()and
                all([f.name for f in (root/s/tag).iterdir()]==['contract.json']for s in 'AB'),'inspect torn job')
            pending.append(n);break
        pair=[]
        for a in 'AB':
            m,st,tape,info=check.fetch(root,a,tag,'updates',n)
            require(m['identity']==args and st['counters']['updates']==n and st['queue']['i']==n,'wrong generation')
            require(len(st['adam']['state'])==10 and all(float(v['step'])==n for v in st['adam']['state'].values()),'Adam')
            require(len(tape.splitlines())==n-budget and info['draws']==n*plan['spec']['batch'],'budget')
            pair.append(dict(key=m['semantic'],weights=m['weights'],state=check.fingerprint(st),tape=sha(tape),parts=m['parts']))
        require(pair[0]==pair[1],'divergence');previous=pair[0];matches[str(n)]=previous;budget=n
    if mode=='after':
        prior=read(dest/'before.json')
        require(prior['registration']==reg and all(matches[k]==v for k,v in prior['committed'].items())and
            budget==plan['spec']['sites'][-1]and read(root/'verified.json')['last']==previous['key'],'resume')
    record=dict(code=digest(HERE),path=name(root),files=digest(dest/'files.json'),count=len(seen),registration=reg,
        committed=matches,budget=budget,contracts_only=pending,verification=digest(root/'verified.json')if mode=='after'else None)
    save(dest/(mode+'.json'),record)
    print(name(dest),key,mode,len(seen),list(matches),pending,previous and previous['key'])
if __name__=='__main__':run(*sys.argv[1:])
