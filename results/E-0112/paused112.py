"""Owner pause, 19 Dec. Read-only against active results. No inference, training, continuation or marker removal."""
from scope112 import *
import bridge112 as store
import collections
HERE=Path(__file__)
HOME=X/'checks/owner-pause-20261219'
OUT=HOME/'checks'/digest(HERE)[:10]
ROOT=X/'supply/leaders'
KEY='2c051e715660238121ee0c028ade1d674ad4b1cf293f7769bc44da92b417c5e4'
def snapshot():
    f=HOME/'snapshot'
    inventory={}
    for p in sorted(ROOT.rglob('*')):
        require(p.resolve()==p,'unexpected link')
        if not p.is_file():continue
        k=p.relative_to(ROOT).as_posix()
        payload=p.read_bytes()
        h=save(f/k,payload)
        require(digest(p)==digest(f/k)==h,'body')
        inventory[k]=dict(sha256=h,bytes=len(payload))
    require(not any(k.endswith('.part')for k in inventory),'unfinished publication')
    meta=dict(root=name(ROOT),registry=KEY,files=inventory,bytes=sum(x['bytes']for x in inventory.values()))
    save(HOME/'manifest.json',meta)
    return f,meta
def verify():
    store.torch.set_num_threads(1)
    require(digest(ROOT/'registration.json')==KEY,'active registration')
    require(digest(ROOT/'STOP')==digest(HOME/'issued.json')and read(ROOT/'STOP')['registration']==KEY,'owner stop marker')
    require(not any((ROOT/k).exists()for k in ['verified.json','A/done.json','B/done.json','A/divergence.json','B/divergence.json']),'already terminal or divergent')
    require(not any((X/'supply'/k/'registration.json').exists() for k in ('suffix','rollouts')),'downstream job started')
    plan=read(ROOT/'registration.json')
    require(all(digest(D/p)==v for p,v in plan['source'].items()),'changed dependency')
    backup,meta=snapshot()
    spec=plan['spec'];a,b=[{p.stem for p in (ROOT/'sync'/s).glob('*.json')}for s in 'AB']
    require(a==b and a and len(a)==sum(k.endswith('/COMMIT')for k in meta['files'])//2,'paired schedule')
    order=[k+'-'+str(c['budget'])for k in spec['order']for c in spec['active'][k]]
    require(set(order[:len(a)])==a and order[len(a)-1]==read(ROOT/'STOP')['target'],'contiguous prefix')
    records={};totals=collections.Counter();closed=[];remaining={}
    for k in spec['order']:
        series=spec['active'][k];parent=spec['start']['key'];prior=b'';progress=[]
        for c in series:
            lim=c['budget'];tag=k+'-'+str(lim)
            if tag not in a:
                remaining.setdefault(k,[]).append(lim);continue
            pairs=[]
            for home in [ROOT,backup]:
                for arm in 'AB':
                    m,state,tape,det=store.fetch(home,arm,tag,'groups',lim)
                    t=m['identity']
                    require(t['registration']==KEY and t['branch']==tag and t['config']==c and t['parent']==parent,'lineage '+tag)
                    require(t['prefix']==sha(prior) and tape.startswith(prior),'cut history')
                    rows=tape.splitlines();last=json.loads(rows[-1])
                    before=json.loads(rows[-2])['commands']if len(rows)>1 else 0
                    require(before<lim<=last['commands']==m['end']['commands'] and last['group']==len(rows)==m['end']['groups'] and
                         last['updates']==m['end']['updates'] and not last['pending'],'physical boundary')
                    require({'net','adam','queue','history','rng','counters'}<=state.keys(),'incomplete state')
                    pairs.append(dict(tag=tag,cut=lim,confirmed=store.receipt(m),steps=m['end'],body=store.fingerprint(state),
                                    content=sha(tape),origin=parent,contract=sha(pack(t))))
            require(all(v==pairs[0]for v in pairs),'state comparison '+tag)
            records[tag]=pairs[0];parent=m['semantic'];prior=tape;progress.append(tag)
        if progress:
            require(len(progress)==len(series),'partial branch')
            closed.append(k);st=records[progress[-1]]['steps'];totals.update({z:st[z]for z in ('commands','groups','updates')})
    require(len(closed)==6 and len(a)==10 and len(order)==32 and len(remaining)==14,'boundary')
    last=records[order[len(a)-1]]
    require(sha(pack(last['confirmed']))==read(ROOT/'STOP')['receipt'],'pause signal')
    extra=sorted({(s.parent.name)for arm in 'AB'for s in (ROOT/arm).glob('*/contract.json')} - a)
    require(set(extra)<=set(order[len(a):len(a)+1]) and not any((ROOT/arm/z).is_dir() and list((ROOT/arm/z).glob('gen-*'))for z in extra for arm in 'AB'),'unexpected next execution')
    result=dict(code=digest(HERE),source=KEY,owner_mark=digest(ROOT/'STOP'),copy=digest(HOME/'manifest.json'),
             entries=len(meta['files']),bytes=meta['bytes'],pairs=len(a),closed=closed,remaining=remaining,programmed_only=extra,
             paired_totals=totals,all=records,latest=last,next=order[len(a)],observed=utc(),
             limit='Partial supply/leaders, no whole batch release. Model, queue, Adam, RNG, historical buffer and tapes agree across both originals and copies. No claim of a completed supplier census or independent seed test.')
    path=OUT/'verified.json'
    if path.exists():result['observed']=read(path)['observed']
    save(path,result)
    print(name(path),result['entries'],result['bytes'],len(closed),len(records),totals,last['tag'],last['steps'],last['confirmed']['key'],last['confirmed']['weights'],result['next'],extra)
if __name__=='__main__':verify()
