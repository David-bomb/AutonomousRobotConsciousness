"""Independent proofs of parentage and compressed cumulative training tapes."""
from banks112 import *
import engine112 as storage
import zlib,contextlib
from unittest.mock import patch
OLD_CHECK=storage.check_tape
def receipt(m):
    return dict(key=m['semantic'],weights=m['weights'],parts=m['parts'],tape=m['tape'],extra=m['extra'])
def contract_of(root,arm,tag,unit=None,budget=None):
    """Both side receipts must already have been compared. Never read a sibling state."""
    folder=root/arm/tag
    t=read(folder/'contract.json')
    if unit:require(unit==t['unit'],'parent unit')
    if budget is not None:require(t['budget']==budget,'parent budget')
    require(t['registration']==digest(root/'registration.json'),'parent registration')
    a,b=[read(root/'sync'/s/(tag+'.json')) for s in ('A','B')]
    require(a==b,'not an agreed parent')
    return t,a
def early_source(arm,tag='B12',root=X/'early'):
    t,want=contract_of(root,arm,tag,'commands',8192)
    require(t['branch']==tag,'early tag')
    meta,state,_,_=load(root/arm/tag,t)
    require(want==receipt(meta),'parent hash')
    return meta['semantic'],state
def parent_files(root,arm,tag):
    folder=root/arm/tag
    return [root/'registration.json',folder/'contract.json',*[root/'sync'/s/(tag+'.json') for s in ('A','B')],
            *[f for p in folder.glob('gen-*') if (p/'COMMIT').is_file() for f in p.iterdir()]]
def compressed_check(tape,meta,state):
    if meta.get('codec')=='zlib':
        z=zlib.decompressobj()
        try:raw=z.decompress(tape)+z.flush()
        except zlib.error as err:raise ValueError('bad compressed tape') from err
        require(z.eof and not z.unused_data and not z.unconsumed_tail,'partial or trailing bytes')
        if meta['unit']=='groups':
            rows=[json.loads(line) for line in raw.splitlines()]
            require(all('adv' in r and len(r['adv'])==(len(r['rides']) if r['accepted'] else 0) for r in rows),'missing advantages')
            require(len(rows)>=1 and not rows[-1].get('pending',0),'incomplete objective')
            require(sum(r.get('applied',0) for r in rows)==state['counters']['updates'],'total updates')
        elif meta['unit']=='updates':
            require(raw.endswith(b'\n'),'offline tape')
            rows=[json.loads(line) for line in raw.splitlines()]
            require(len(rows)==meta['budget']-meta.get('start_step',0)>0,'update count')
            require(all(r['step']==i for i,r in enumerate(rows,1+meta.get('start_step',0))),'update order')
            require(state['queue']['i']==meta['budget'],'sample cursor')
        else:require(meta['unit']=='transform' and meta['budget']==0 and raw,'transform')
        OLD_CHECK(raw,meta,state)
    else: OLD_CHECK(tape,meta,state)
@contextlib.contextmanager
def codec():
    with patch.object(storage,'check_tape',compressed_check):yield
def obtain(folder,t,required=True):
    require(t['codec']=='zlib','codec')
    with codec():out=load(folder,t,required)
    if out is None:return
    m,s,tape,a=out
    return m,s,zlib.decompress(tape),a
def commit(folder,t,state,tape,details):
    require(t.get('codec')=='zlib','codec')
    save(folder/'contract.json',t)
    with codec():m=publish(folder,t,state,zlib.compress(tape,3),details)
    out=obtain(folder,t)
    require(out[0]==m and out[2]==tape,'publication roundtrip')
    return out
def fetch(root,arm,tag,unit,budget):
    t,want=contract_of(root,arm,tag,unit,budget)
    require(t['branch']==tag,'named parent')
    m,state,tape,info=obtain(root/arm/tag,t)
    require(receipt(m)==want,'verified boundary')
    return m,state,tape,info
def peer_inputs(root,tags):
    return [root/'sync'/s/(t+'.json') for s in ('A','B') for t in tags]
def paired_register(root,spec,files):
    setup()
    require((A/'seal.json').is_file(),'archive')
    return pin(root,dict(archive=read(A/'seal.json'),device=profile(torch),**spec),files)
def registered_spec(root):
    p=root/'registration.json'; plan=read(p)
    require(plan['spec']['device']==profile(torch),'GPU profile')
    require(plan['spec']['archive']==read(A/'seal.json'),'seal')
    for f,h in plan['source'].items():require(digest(D/f)==h,'changed code or input '+f)
    return digest(p),plan['spec']
def own_pools(arm):
    early=X/'early'/arm
    b=read(early/'B00.json')
    require(b['schedule']==digest(early/'pools.json'),'schedule changed')
    for a in ('A','B'):require(read(early.parent/'sync'/a/'B00.json')==b,'B00')
    pools,rejected=first_pools(read(early/'pools.json'))
    require(all(pools[str(i)] for i in range(1,7)) and pools['short'],'empty pool')
    train=read(X/'checks/training-ids.json')
    more=make_frontier(set(train['native']))
    require(sha(pack(more))==train['front'] and train['retry']==retry_set(more),'map identity')
    return pools,more,train['retry'],rejected
def pool_inputs(arm):
    early=X/'early'
    return [*raw_inputs(),early/arm/'pools.json',early/arm/'B00.json',*peer_inputs(early,['B00']),X/'checks/training-ids.json']
def own_input(root,arm,inputs):
    # Training readers can consume registration, same side and explicit immutable dependencies only.
    return fresh_only(root/arm,[*inputs,root/'registration.json',A/'seal.json'])
def tape_text(data):return b''.join(pack(r)+b'\n' for r in data)
def hash_code(*names):return [X/(s+'112.py') for s in names]
CORE=hash_code('scope','engine','bridge','pools','banks','online','early')+[e(105)/'cuda_profile.py',e(106)/'generations.py']
def run_pair(main,root,args):
    import subprocess
    require(not (root/'STOP').exists(),'resolve prior stop')
    jobs={}
    root.mkdir(exist_ok=True,parents=True)
    tag=utc().replace(':','-')[:19]
    for arm in ('A','B'):
        with (root/f"{arm}-{tag}.log").open('xb') as f:
            jobs[arm]=subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(main),*args,arm],stdout=f,stderr=subprocess.STDOUT)
    print(tag,args,{a:p.pid for a,p in jobs.items()},flush=True)
    while jobs:
        for a,p in list(jobs.items()):
            ret=p.poll()
            if ret is None:continue
            print(utc(),a,ret,flush=True)
            if ret and not (root/'STOP').exists():save(root/'STOP',dict(utc=utc(),error=a,returncode=ret))
            del jobs[a]
        if jobs:time.sleep(2)
    require(not (root/'STOP').exists(),'worker error')
    x,y=[read(root/a/'done.json') for a in ('A','B')]
    require(x==y,'unequal terminal results')
    save(root/'verified.json',x)
