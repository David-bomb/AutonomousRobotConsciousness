"""H-02. Protect and re-open the five paired peaks from the local-amount control."""
from scope112 import *
import bridge112 as storage
HERE=Path(__file__);WHERE=X/'checks/fifth'/digest(HERE)[:10]
ROOT=X/'local-offset/supply/peak'
KEY='556e7c187dbc7cfbf35b517ff9b8b9144bce89c11dd9eec5e816001a8e14c8de'
def inspect():
    require(digest(ROOT/'registration.json')==KEY,'control')
    reg=read(ROOT/'registration.json');spec=reg['spec']
    require(spec['primary'] is False and spec['abs_commands']==73405 and
        all(digest(D/k)==h for k,h in reg['source'].items()),'pinned settings')
    report={}
    for code,schedule in spec['active'].items():
        start=spec['start']['key'];prior=b''
        for c in schedule:
            tag=code+'-'+str(c['budget'])
            sealed=[]
            for s in 'AB':
                m,st,tape,extra=storage.fetch(ROOT,s,tag,'groups',c['budget'])
                t=m['identity']
                require(t['registration']==KEY and t['config']==c and t['parent']==start and
                      t['prefix']==sha(prior) and tape.startswith(prior)and len(tape)>len(prior),'chain')
                records=tape.splitlines()
                require(json.loads(records[-2])['commands']<c['budget']<=json.loads(records[-1])['commands']==m['end']['commands'],'actual')
                sealed.append(dict(proof=storage.receipt(m),counters=m['end'],state=storage.fingerprint(st),steps=len(records),
                                   tape=sha(tape),contract=sha(pack(t))))
            require(sealed[0]==sealed[1],'peer mismatch')
            report[tag]=sealed[0];prior=tape;start=m['semantic']
    require(len(report)==5,'scope')
    return report
def run(mode):
    storage.torch.set_num_threads(1)
    if mode=='before':
        require(not any((ROOT/f).exists() for f in ('verified.json','A/done.json','B/done.json','STOP')),'expected interruption')
        old={};z=0
        for p in ROOT.rglob('*'):
            require(p.resolve()==p,'nonlocal')
            if not p.is_file():continue
            v=p.read_bytes();k=p.relative_to(ROOT).as_posix()
            old[k]=save(WHERE/'files'/k,v)
            require(digest(p)==digest(WHERE/'files'/k)==old[k],'archive')
            z+=len(v)
        require(len(old)==77 and z==25009526 and sum(k.endswith('/COMMIT')for k in old)==10,'inventory')
        save(WHERE/'before.json',dict(code=digest(HERE),registration=KEY,files=old,bytes=z,checkpoints=inspect()))
    else:
        require(mode=='after','mode')
        before=read(WHERE/'before.json')
        require(before['code']==digest(HERE)and before['checkpoints']==inspect(),'state after resume')
        require(all(digest(ROOT/k)==h==digest(WHERE/'files'/k)for k,h in before['files'].items()),'original changed')
        added=sorted(p.relative_to(ROOT).as_posix()for p in ROOT.rglob('*')if p.is_file() and p.relative_to(ROOT).as_posix()not in before['files'])
        require(not any('/gen-'in k or k.startswith('sync/')or k.endswith('/contract.json')for k in added),'unexpected recalculation')
        published=read(ROOT/'verified.json')
        for s in 'AB':require(read(ROOT/s/'done.json')==published,'missing publication')
        require(published['registration']==KEY and {i['stage']:i['key']for seq in published['outputs'].values() for i in seq}
           =={k:v['proof']['key']for k,v in before['checkpoints'].items()},'publication')
        save(WHERE/'after.json',dict(before=digest(WHERE/'before.json'),added=added,unchanged=len(before['files']),
             published=digest(ROOT/'verified.json'),unchanged_states=10,scope='H-08 local control only, no descendant'))
    print(name(WHERE),mode,'all five receipts confirmed twice')
if __name__=='__main__':run(sys.argv[1])
