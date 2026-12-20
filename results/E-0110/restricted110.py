from online110 import *
def parameter_set(k):
    if k in ('R39','R40'):return set(range(10))
    if k=='R43':return {8,9}
    if k=='R46':return {6,7,8}
    return {6}
def validate_adam(learner,c):
    import torch
    selected=parameter_set(c.tag)
    old=frozen(c.donor)['state']
    seen=set()
    counts=set()
    for i,(name,p) in enumerate(learner.net.named_parameters()):
        check(p.requires_grad==(i in selected),name)
        if i not in selected:check(torch.equal(old[name],p.detach().cpu()),name)
        if p not in learner.optim.state:continue
        s=learner.optim.state[p]
        n=int(s['step'])
        check(all(s[x].is_cuda and torch.isfinite(s[x]).all() for x in ['exp_avg','exp_avg_sq']),name)
        if i in selected:check(n==learner.updates,name)
        else:
            counts.add(n)
            check(0<n<=learner.updates and all(not s[x].count_nonzero() for x in ('exp_avg','exp_avg_sq')),name)
        seen.add(i)
    check(seen in (selected,set(range(10))) and len(counts)<=1,c.tag)
def execute(e,c,begin=None):
    info=plan(e,c)
    label=info["label"]
    home=BR/label
    key=bind(home/"registration.json",info)
    bind(home/'mask-audit.json',dict(registration=key,driver=digest(Z/'restricted110.py'),rule='strict counters for trainable parameters; frozen state may only have zero moments and identical weights'))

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
            validate_adam(learner,c)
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


if __name__=='__main__':
    e=runtime(setup(True))
    for k in sys.argv[1:]:
        for a in ARMS:
            if (BR/(k+'-'+a)/'closed.json').exists():continue
            random.seed(seed(k))
            np.random.seed(seed(k))
            execute(e,course_of(e,k,a))
