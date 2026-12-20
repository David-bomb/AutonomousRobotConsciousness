from stream112 import *
import subprocess
from collections import OrderedDict
def normalized(st):
    rng=st['rng']
    n=rng['numpy']
    source=dict(st,net=OrderedDict(st['net']),counters={k:st['counters'][k] for k in ('groups','commands','updates')},
        rng=dict(python=rng['python'],shuffle=rng['random'],cpu=rng['cpu'],gpu=rng['gpu'],numpy=(n[0],n[1].tolist(),*n[2:])))
    return {k:fingerprint(v) for k,v in source.items()}
R0=X/'checks/group'
def control(mode):
    setup()
    weights=archival('B12')
    base=read(F/'train-pools.json');fam=read(F/'family-frontier/train.json')
    train=read(X/'checks/training-ids.json')
    require(sha(pack(base))==train['base'] and sha(pack(fam))==train['front'],'base')
    a='grpo-g4-grpo-s95002-family-fixed'
    cfg=blocks(read(X/'resolved.json')['registrations'][a])[0]
    plan=read(e(106)/'state-trace.json');exp=read(e(106)/'verification.json')
    code=sha(pack(seal_code(SOURCE_CODE)))
    q,p=standard(cfg,base,fam,None);rows=rows_of(p)
    l=new_learner(weights,cfg);h={};begin(q,cfg)
    ref=dict(parent=initial_weights(weights),seed=95002,registration=code,branch='check',unit='groups',codec='zlib',budget=1,width=4)
    if mode=='resume':
        m,st,tape,aux=obtain(R0/'cut',ref)
        h=install(l,q,st)
    elif mode=='plain':
        train,proof=sample_groups(l,q,h,cfg,rows,limit=1)
        tape=tape_text(train)
        out=obtain(R0/'cut',ref,False)
        if out is None:out=commit(R0/'cut',ref,full(l,q,h),tape,dict(probe=proof))
        m,st,saved,aux=out
        require(saved==tape and fingerprint(st)==fingerprint(full(l,q,h)),'first round')
        for key,v in normalized(st).items():require(v==plan[1]['parts'][key],key+' group 1')
        for wrong in [dict(parent='foreign'),dict(budget=2),dict(branch='name'),dict(registration='other')]:
            try:obtain(R0/'cut',dict(ref,**wrong))
            except ValueError:pass
            else:raise ValueError('bad identity accepted')
        for b in [zlib.compress(tape)[:-1],zlib.compress(tape)+b'z',zlib.compress(tape[:-1])]:
            try:compressed_check(b,dict(ref,end=st['counters']),st)
            except ValueError:pass
            else:raise ValueError('bad stream')
    else:raise ValueError(mode)
    start=time.monotonic()
    work,proof=sample_groups(l,q,h,cfg,rows,limit=16)
    elapsed=time.monotonic()-start
    t=dict(ref,budget=plan[2]['end']['commands'],parent=m['semantic'])
    out=obtain(R0/mode,t,False)
    if out is None:out=commit(R0/mode,t,full(l,q,h),tape+tape_text(work),dict(probe=proof))
    m,st,saved,aux=out
    require(saved==tape+tape_text(work) and fingerprint(st)==fingerprint(full(l,q,h)),'duplicate run')
    tape=saved
    for k,v in normalized(st).items():require(v==plan[2]['parts'][k],k+' group 16')
    require(all(m['end'][k]==v for k,v in plan[2]['end'].items()),'counts')
    old=b''.join((p/'groups.jsonl').read_bytes() for p in sorted((e(106)/'A/generations').iterdir())[1:3])
    prior=[json.loads(line) for line in old.splitlines()];new=[json.loads(line) for line in tape.splitlines()]
    require(len(prior)==len(new)==16 and all(all(x[k]==v for k,v in y.items()) for x,y in zip(new,prior)),'per-group data')
    if mode=='resume':
        mm=obtain(R0/'plain',t)[0];require(receipt(mm)==receipt(m),'process restart')
        save(R0/'success.json',dict(meta=receipt(m),against='E-0106 first 16 groups all fields',rejected=7))
    print(mode,elapsed,round(1706/elapsed,2),m['semantic'],flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:control(sys.argv[1])
    else:
        for mode in ('plain','resume'):subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,mode],check=True)
