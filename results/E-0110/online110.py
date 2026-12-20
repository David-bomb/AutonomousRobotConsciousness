from safe110 import *
from collections import defaultdict, Counter
from types import SimpleNamespace
import random,math,time,msvcrt,copy
from unittest.mock import patch
import numpy as np
RETRY=F/"greedy-retry"
SEAL=MOUNT/"seal.json"
def runtime(torch):
    import protocol,objectives
    from protocol import course
    from policy_impl import batch,encode,Navigator
    from runtime import tensors
    from paired_curriculum import CFG
    from alternatives import PolicyLearner
    ns=dict(torch=torch,course=course,random=random,defaultdict=defaultdict,update=objectives.update,batch=batch,
            logps=objectives.logps,token_loss=objectives.token_loss,WIDTH=16,tensors=tensors,encode=encode,
            SEED=SEED,PolicyLearner=PolicyLearner,CFG=CFG,DONORS=protocol.DONORS,HERE=F,read=read,digest=digest)
    extract(source("measure.py"),["initialize"],ns)
    extract(source("protocol.py"),["Schedule"],ns)
    extract(source("night.py"),["collect"],ns)
    extract(source("pooled_groups.py"),["partition","fit_pooled"],ns)
    return SimpleNamespace(**ns,obj=objectives,model=Navigator)
def normalized(q):
    fields=vars(q).copy()
    for k,obj in vars(q).items():
        if isinstance(obj,random.Random):fields[k]=obj.getstate()
    fields["rng"]={k:v.getstate() for k,v in q.rng.items()}
    fields["weak"]=sorted(q.weak)
    return fields
def dev(torch,course,net,label,b,folder,key,desc):
    out=Z/"frozen"/label/str(b)
    bind(out/"binding.json",dict(key=key,state=name(folder),budget=b,description=desc,dev=digest(oldfile(DEV))))
    file=out/"weights.pt"
    if not file.exists():put(file,encode(dict(encoder="cnn",state=dict(net.state_dict()))))
    weights=frozen(file)["state"]
    check(all(torch.equal(t.cpu(),weights[k]) for k,t in net.state_dict().items()),"Frozen")
    rows=course.assess_rows("dev")
    ids=[v["name"] for v in rows]
    check(ids==[v["name"] for v in lines(DEV)] and len(set(ids))==100,"Dev")
    net.eval()
    with torch.inference_mode(),patch.object(course,"note",lambda *a,**kw:None):
        score=course.evaluate(net,rows,out/"dev",file)
    panel=read(out/"dev/rides.json")
    check(read(out/"dev/plan.json")==dict(weights=digest(file),greedy=True,ids=ids) and len(panel)==100 and
          set(ids)=={v["name"] for v in panel} and sum(v["success"] for v in panel)==score["successes"],"Scores")
    net.train()
    return dict(weights=digest(file),rides=digest(out/"dev/rides.json"),dev=score["successes"],actions=sum(r["steps"] for r in panel))

def course_of(e,tag,arm):
    rec=mount()["roster"][tag]
    bounds=rec['target']
    regs=[read(oldfile(orig(tag,b)/'config.json'))for b in bounds]
    configs=[r['config']for r in regs]
    cfg=configs[0]
    check(all(v==dict(cfg,budget=b) for v,b in zip(configs,bounds)) and all(r['method_implementation']==digest(F/'objectives.py')for r in regs),'config')
    check(cfg['seed']==seed(tag) and cfg['method']=='grpo' and cfg['group']==4 and cfg['starts_per_batch']==16 and cfg['learning_rate']==2.5e-5,'method')
    filesame(RETRY/'candidates.json',read(Z/'support-v1/seal.json')['files'][name(RETRY/'candidates.json')])
    tasks=read(oldfile(F/'train-pools.json'))
    tasks.update(read(oldfile(V)))
    ns=dict(Schedule=e.Schedule,random=random,defaultdict=defaultdict,OUT=RETRY,read=read,digest=digest)
    extract(source("retry_course.py"),["RetrySchedule"],ns)
    q=ns["RetrySchedule"](tasks,cfg['seed'])
    q.begin_block(cfg)
    rows={r['task_id']:r for pool in tasks.values() for r in pool}
    return SimpleNamespace(q=q,mode='pool',seed=cfg['seed'],donor=donor(W[tag]['parent'],arm),rows=rows,index={},cfg=cfg,configs=configs,
       steps=bounds,width=cfg['group'],batch=cfg['starts_per_batch'],lr=cfg['learning_rate'],
       method=cfg['method'],arm=arm,tag=tag,front=cfg['selection_sha'],bank=sha(pack(tasks)),row_hash=sha(pack(rows)))
def restrict(tag,net):
    import torch
    if tag in ('R39','L38','R40'):return
    ns=dict(torch=torch,UNITS=read(oldfile(register('T46')))['units'])
    if tag in ('D43','R43'):
        extract(source('diagonal_restricted.py'),['restrict'],ns)
        ns['restrict'](net)
    elif tag in ('R46','T46'):
        extract(source('service_head_training.py'),['limited'],ns)
        ns['limited'](net)
    else:
        cols={'R44':[552+7*i+j for i in range(9) for j in (5,6)],'R45':[553+7*i for i in range(9) if i!=4],
              'R47':list(range(512,544)),'R48':list(range(512,544)),'RN49':read(oldfile(register('N49')))['columns'],'M1':[623]}
        ns['COLUMNS']=cols[{'W44':'R44','W45':'R45'}.get(tag,tag)]
        extract(source('service_window_training.py'),['limit'],ns)
        ns['limit'](net)
def plan(e,c):
    return dict(label=c.tag+"-"+c.arm,tag=c.tag,arm=c.arm,seed=c.seed,archive=digest(SEAL),extra=digest(Z/"support-v1/seal.json"),
       profile=profile(e.torch),history=digest(Z/"history.json"),sources={k:digest(Z/k) for k in
       ("safe110.py","history110.py","online110.py")},thresholds=c.steps,configs=c.configs,
       mode=c.mode,lr=c.lr,parents={name(c.donor):digest(c.donor)},sampler=c.front,rows=c.row_hash,bank=c.bank,
       init="fresh Adam, registered grpo initial seeds; parameters only" if not hasattr(c,"special") else c.special,
       track="Equal command thresholds. Finish the last full group and flush at each boundary. No selection by dev.")
def init(e,c):
    torch=e.torch
    l=e.initialize("grpo",c.seed)
    check(not l.optim.state and l.commands==l.updates==0 and l.cfg["batch"]==48,"Initialize")
    l.net.load_state_dict(torch.load(c.donor,weights_only=True,map_location="cuda")["state"])
    for z in l.optim.param_groups:z["lr"]=c.lr
    restrict(c.tag,l.net)
    return l
def snapshot(e,l,c,h):
    r=e.torch
    npstate=np.random.get_state()
    return dict(net=l.net.state_dict(),adam=l.optim.state_dict(),queue=normalized(c.q),history=h,
        counters=dict(groups=c.q.i,commands=l.commands,updates=l.updates),
        rng=dict(python=random.getstate(),shuffle=l.rng.getstate(),cpu=r.get_rng_state(),gpu=r.cuda.get_rng_state(),
                 numpy=(npstate[0],npstate[1].tolist(),*npstate[2:])))
def install(e,l,c,h):
    raw=copy.deepcopy(h["queue"])
    q=c.q
    check(set(vars(q))==set(raw) and q.keys==raw["keys"] and set(q.rng)==set(raw["rng"]),"Scheduler identity")
    for k in ("strata","family","choices","front","variant","decision","pairs"):
        if k in raw:check(getattr(q,k)==raw[k],"Schedule "+k)
    for k,v in raw.items():
        if isinstance(getattr(q,k),random.Random):getattr(q,k).setstate(v)
        elif k in ("rng","draw_rng"):
            for j,state in v.items():getattr(q,k)[j].setstate(state)
        else:setattr(q,k,set(v) if k=="weak" else v)
    check(fingerprint(normalized(q))==fingerprint(raw),"Queue")
    l.net.load_state_dict(h["net"])
    l.optim.load_state_dict(h["adam"])
    l.commands=h["counters"]["commands"]
    l.updates=h["counters"]["updates"]
    d=h["rng"]
    random.setstate(d["python"])
    l.rng.setstate(d["shuffle"])
    e.torch.set_rng_state(d["cpu"])
    e.torch.cuda.set_rng_state(d["gpu"])
    v=d["numpy"]
    np.random.set_state((v[0],np.array(v[1],dtype=np.uint32),*v[2:]))
    check(parts(snapshot(e,l,c,h["history"]))==parts(h),"Wrong installation")
    return copy.deepcopy(h["history"])
def block(e,l,c,h,b):
    rows=[]
    adv=[]
    paths=[]
    while len(rows)<c.batch and l.commands<b:
        tid,kind=c.q.next()
        if c.mode=="decision":
            seq,rides=e.panel(l.net,c.rows[tid],c.index[tid],l.rng.getrandbits(52),True,"cuda")
        else:seq,rides=e.collect(l,c.rows[tid],c.width)
        rewards=[r["actual_return"] for r in rides]
        wins=sum(z["success"] for z in rides)
        check(len(rides)==c.width and len(seq)==c.width and all(len(p)==r["steps"] for p,r in zip(seq,rides)),"Group")
        if wins!=c.width:c.q.weak.add(tid)
        l.commands+=sum(map(len,seq))
        accept=e.obj.accepted(c.method,rides)
        if accept:
            paths.extend(seq)
            adv.extend(e.obj.advantages(rewards,c.method,tid,h))
        rows.append(dict(group=c.q.i,task=tid,kind=kind,wins=wins,varying=min(rewards)!=max(rewards),accepted=accept,
            commands=l.commands,updates=l.updates,mean_loss=None,clip_fraction=None,max_grad=0.,rides=rides))
    if paths:
        s=l.updates
        if c.mode=="decision":
            stats=e.fit(l,paths,adv,c.method)
            expect=4*math.ceil(len(rows)/4)
        elif c.mode=="pool":
            stats=e.fit_pooled(l,paths,adv,c.method)
            expect=len(paths)//2
        else:
            stats=e.obj.fit(l,paths,adv,c.method)
            expect=2*math.ceil(len(paths)/4) if c.method=="gspo" else 2*math.ceil(sum(map(len,paths))/48)
        check(len(stats)==expect==l.updates-s,"Update count")
        rows[-1].update(updates=l.updates,mean_loss=sum(x[0] for x in stats)/len(stats),
            clip_fraction=sum(x[1] for x in stats)/len(stats),max_grad=max(x[2] for x in stats),
            fit=dict(groups=len(rows),norms=[x[2] for x in stats],nonzero_advantages=sum(a!=0. for a in adv)))
    return b"".join((json.dumps(x,separators=(",",":"),allow_nan=False)+"\n").encode() for x in rows)
def execute(e,c,begin=None):
    info=plan(e,c)
    label=info["label"]
    home=BR/label
    key=bind(home/"registration.json",info)
    with (home/"lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        store=Store(home/"generations",label,key,c.steps,width=c.width)
        learner=init(e,c)
        if (home/"closed.json").exists():
            check(store.recover().key==read(home/"closed.json")["key"] and not store.rejected,"State receipt")
            return
        if (home/"generations").exists():
            h=store.restore(lambda z:install(e,learner,c,z))
            print("Resuming",label,store.frames[-1].end,store.rejected,flush=True)
        else:
            h={}
            if begin:h=begin(e,learner,c)
            store.commit(snapshot(e,learner,c,h),b"",c.steps[0])
        t0=time.monotonic()
        while learner.commands<c.steps[-1]:
            b=store.next_budget(store.frames[-1])
            start=learner.commands
            buf=[]
            while learner.commands<b and learner.commands-start<4096:
                buf.append(block(e,learner,c,h,b))
            check(all(int(v["step"])==learner.updates and v["exp_avg"].is_cuda and
                e.torch.isfinite(v["exp_avg_sq"]).all() for v in learner.optim.state.values()),"Adam")
            require_strict(e.torch)
            f=store.commit(snapshot(e,learner,c,h),b"".join(buf),b)
            if f.receipt["closed"] or len(store.frames)%16==0:
                print(label,b,f.end,f.receipt["parts"]["net"][:12],round(time.monotonic()-t0,1),flush=True)
        head=store.recover()
        check(not store.rejected and [f.receipt["budget"] for f in store.frames if f.receipt["closed"]]==c.steps,"Truncated")
        results={}
        for f in store.frames:
            if not f.receipt["closed"]:continue
            b=f.receipt["budget"]
            st=decode((f.folder/"state.pt").read_bytes(),f.receipt)
            learner.net.load_state_dict(st["net"])
            out=dev(e.torch,e.course,learner.net,label,b,f.folder,f.key,f.end)
            results[b]=dict(key=f.key,parts=f.receipt["parts"],state=f.receipt["file"],end=f.end,prefix=f.receipt["prefix"],**out)
            print(label,"dev",b,out["dev"],flush=True)
        bind(home/"closed.json",dict(key=head.key,registration=key,points=results))

def main():
 e=runtime(setup(True))
 for tag in sys.argv[1:]:
    check(online(tag),tag)
    for arm in ARMS:
        random.seed(seed(tag))
        np.random.seed(seed(tag))
        c=course_of(e,tag,arm)
        execute(e,c)
if __name__=='__main__':main()
