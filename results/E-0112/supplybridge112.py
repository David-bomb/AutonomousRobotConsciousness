"""H-02. Immutable prefix checks for paired supply jobs. No launch, repair or deletion."""
from scope112 import *
import bridge112 as db
HERE=Path(__file__)
def inspect(path,registration,expected,final=False):
    book=read(path/'registration.json');schema=book['spec']
    require(digest(path/'registration.json')==registration and all(digest(D/n)==h for n,h in book['source'].items()),'inputs')
    cuts=[(key+'-'+str(cfg['budget']),key,cfg) for key in schema['order'] for cfg in schema['active'][key]]
    first={i for i,k,c in cuts[:expected]};require(len(first)==expected and expected<len(cuts),'bound')
    if not final:
        require(not any((path/k).exists()for k in ('verified.json','A/done.json','B/done.json','STOP')),'active or complete')
        require(not list(path.rglob('*.part')),'pending file')
    records={}
    for arm in 'AB':
        if not final:
            require({f.stem for f in (path/'sync'/arm).glob('*.json')}==first,'exact prefix')
            require(len(list((path/arm).glob('*/gen-*')))==expected,'extra generations')
            require({f.parent.name for f in (path/arm).glob('*/contract.json')}-first<={cuts[expected][0]},'unexpected contract')
        old=None
        for tag,k,c in cuts[:expected+int(final)]:
            if k!=old:
                parent='RANDOM-'+str(c['seed']) if c['origin']=='scratch' else schema['start']['key']
                prior=b''
            n=c['budget']
            require(len(list((path/arm/tag).glob('gen-*/COMMIT')))==1,'generation')
            m,state,tape,details=db.fetch(path,arm,tag,'groups',n)
            t=m['identity']
            require(t['registration']==registration and t['branch']==tag and t['parent']==parent and t['prefix']==sha(prior) and
                tape.startswith(prior) and t['config']==c and t['seed']==c['seed'],'lineage '+tag)
            rows=tape.splitlines();last=json.loads(rows[-1])
            require(json.loads(rows[-2])['commands']<n<=last['commands']==m['end']['commands'] and
                last['updates']==m['end']['updates'] and len(rows)==last['group']==m['end']['groups'] and not last['pending'],'crossing')
            require({'net','adam','queue','history','rng','counters'}<=state.keys(),'state')
            x=dict(parent=parent,tape=sha(tape),steps=m['end'],receipt=db.receipt(m),contract=sha(pack(t)),state=db.fingerprint(state))
            if arm=='A':records[tag]=x
            else:require(x==records[tag],'paired '+tag)
            prior=tape;parent=m['semantic'];old=k
    return records,cuts[expected][0],cuts[expected-1][0]
def run(mode,kind,size,h):
    db.torch.set_num_threads(1)
    n=int(size)
    require(kind in ('leaders','suffix','rollouts') and mode in ('before','after') and n>0 and len(h)==64,'args')
    path=X/'supply'/kind
    base=X/'checks/supply-continuity'/digest(HERE)[:10]/(kind+'-'+size)
    require(h==digest(path/'registration.json'),'unexpected registration')
    if mode=='before':
        inventory={};total=0
        for f in sorted(path.rglob('*')):
            require(f.resolve()==f,'link')
            if not f.is_file():continue
            k=f.relative_to(path).as_posix()
            data=f.read_bytes();t=save(base/'files'/k,data)
            require(t==digest(f)==digest(base/'files'/k),'copy')
            inventory[k]=t;total+=len(data)
        rows,nxt,prior=inspect(path,h,n)
        require(len(rows)==n and sum(k.endswith('/COMMIT') for k in inventory)==2*n,'count')
        check=base/'before.json'
        save(check,dict(registration=h,code=digest(HERE),checks=rows,previous=prior,upcoming=nxt,files=inventory,bytes=total))
        print(name(check),len(inventory),total,n,prior,rows[prior]['steps'],rows[prior]['receipt']['key'],nxt,flush=True)
    else:
        pre=read(base/'before.json')
        require(digest(HERE)==pre['code']and pre['registration']==h,'plan')
        require(all(digest(path/k)==v==digest(base/'files'/k)for k,v in pre['files'].items()),'sources')
        rows,nxt,prior=inspect(path,h,n,True);added=rows.pop(nxt)
        require(rows==pre['checks']and nxt==pre['upcoming']and prior==pre['previous'],'unchanged')
        check=base/'after.json'
        save(check,dict(before=digest(base/'before.json'),stable=n,unchanged=len(pre['files']),next_point=nxt,result=added))
        print(name(check),len(pre['files']),n,nxt,added['steps'],added['receipt']['key'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
