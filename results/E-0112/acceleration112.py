"""Isolated numerical gates before any use of a stochastic action graph."""
import fast112
from fastfit112 import *
import statistics
def location():return X/'checks/choice-speed'/digest(Path(__file__))[:10]
def invoke(old):
    a=old.exp().multinomial(1)
    return torch.cat([a.to(old.dtype),old.gather(1,a)],1)
def kernel(old):
    p=old.exp()
    # Reject NaNs, non-finite values and nonnormalizable rows on device.
    torch._assert_async((torch.isfinite(p).all() & (p.sum(1)>0).all()),'invalid action weights')
    noise=torch.empty_like(p).exponential_()
    a=torch.div(p,noise,out=noise).argmax(1,keepdim=True)
    return torch.cat([a.to(old.dtype),old.gather(1,a)],1)
class Choice:
    def __init__(self):self.graphs={};self.stream=None
    def __call__(self,old):
        size=old.shape[0]
        require(old.shape==(size,8) and old.is_cuda and old.dtype==torch.float32 and old.is_contiguous(),'sampling matrix')
        if size not in self.graphs:
            origin=torch.cuda.get_rng_state()
            if self.stream is None:self.stream=torch.cuda.Stream()
            test=old.clone();s=self.stream
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):answer=kernel(test)
            torch.cuda.current_stream().wait_stream(s)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=s):result=kernel(test)
            torch.cuda.set_rng_state(origin)
            self.graphs[size]=test,g,result
        test,g,result=self.graphs[size]
        test.copy_(old);g.replay()
        return result
class Fast(fast112.Forward):
    def __init__(self,l):
        super().__init__(l);self.act=Choice()
    @torch.no_grad()
    def __call__(self,l,row,group):
        require(l.net is self.net,'changed learner')
        rides=[course.CourseRide(row) for _ in range(group)]
        paths=[[] for _ in rides];records=[None]*group
        active=list(range(group));cache={}
        while active:
            views=[rides[i].view() for i in active]
            fresh=list(dict.fromkeys(v for v in views if v not in cache))
            if fresh:
                states=[observation(v) for v in fresh]
                logs=self.score(states)
                cache.update((v,(s,p)) for v,s,p in zip(fresh,states,logs.unbind()))
            old=torch.stack([cache[v][1] for v in views])
            result=self.act(old).tolist()
            keep=[]
            for i,v,(a,prob) in zip(active,views,result):
                action=int(a);paths[i].append((cache[v][0],action,prob))
                if rides[i].step(action)[1]:records[i]=rides[i].record()
                else:keep.append(i)
            active=keep
        return paths,records
@torch.no_grad()
def cases():
    setup()
    root=location();ncase=128
    spec=dict(device=profile(torch),code=seal_code([Path(__file__),X/'fast112.py',X/'fastfit112.py']),seed=95002,
       sizes=list(range(1,33)),per_size=ncase,gate='identical action / log-probability / RNG after every draw. No change to active branches.')
    save(root/'registration.json',spec)
    new=Choice();h=hashlib.sha256();timings=[]
    for n in range(1,33):
        x=torch.randn(ncase,n,8,dtype=torch.float32,device='cpu')
        x[::4]=0;x[1::4]*=100;x[2::4]*=7;x[3::4]*=.08
        x=x.cuda().log_softmax(2)
        for i in range(ncase):
            start=torch.cuda.get_rng_state()
            y=invoke(x[i]);rng=torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(start)
            z=new(x[i])
            same=bool(torch.equal(y,z) and torch.equal(rng,torch.cuda.get_rng_state()))
            if not same:
                save(root/'failed.json',dict(n=n,index=i,ref=y.tolist(),other=z.tolist(),rng=torch.equal(rng,torch.cuda.get_rng_state())))
                raise ValueError('not identical')
            h.update(y.cpu().numpy().tobytes());h.update(rng.numpy().tobytes())
        if n in (1,4,8,16,32):
            seq=[]
            for fn in (invoke,new,new,invoke):
                torch.cuda.synchronize();t0=time.monotonic()
                for r in x:fn(r).tolist()
                seq.append(time.monotonic()-t0)
            timings.append(dict(size=n,plain=(seq[0]+seq[3])*.5,graph=(seq[1]+seq[2])*.5))
            print(n,timings[-1],flush=True)
    save(root/'rng.json',dict(checks=ncase*32,trace=h.hexdigest(),timings=timings))
def live():
    setup();root=location()
    require(read(root/'rng.json')['checks']==4096,'all shapes')
    cfg=blocks(read(X/'resolved.json')['registrations']['grpo-g4-grpo-s95002-family-fixed'])[0]
    parent=archival('B12')
    base=read(F/'train-pools.json');fam=read(F/'family-frontier/train.json')
    ref=read(X/'checks/speed'/digest(X/'fastfit112.py')[:10]/'graph.json')
    r={}
    for i,cl in enumerate((Fast,fast112.Forward,fast112.Forward,Fast)):
        l=new_learner(parent,cfg)
        q,p=standard(cfg,base,fam,None);rows=rows_of(p);begin(q,cfg);h={}
        fn=cl(l);fit=Mini(l)
        steps=[]
        def see(opt,args,kwargs):
            steps.append(fingerprint([tuple(t.grad for t in l.net.parameters()),l.optim.state_dict(),l.net.state_dict()]))
        handle=l.optim.register_step_post_hook(see)
        t=time.monotonic();train,proof=sample_groups(l,q,h,cfg,rows,limit=16,collect=fn,fit=fit)
        elapsed=time.monotonic()-t;handle.remove();state=full(l,q,h)
        out=dict(probe=proof,tape=sha(tape_text(train)),all=fingerprint(state),gradients=steps)
        save(root/(str(i)+'.json'),dict(mode=cl.__name__,elapsed=elapsed,**out))
        require(all(v==ref[k] for k,v in out.items()),'control')
        r[i]=elapsed
        print(i,cl.__name__,elapsed,len(steps),flush=True)
    ratio=(r[0]+r[3])/(r[1]+r[2])
    save(root/'result.json',dict(same=True,times=r,ratio=ratio,eligible=ratio<.97))
if __name__=='__main__':
    if sys.argv[1]=='rng':cases()
    elif sys.argv[1]=='live':live()
