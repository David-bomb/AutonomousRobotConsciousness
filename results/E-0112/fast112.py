"""Exact forward graph. Never capture categorical sampling, backpropagation or Adam."""
from stream112 import *
class Forward:
    def __init__(self,l,mode='graph'):
        self.net=l.net;self.mode=mode;self.tables={};self.seen=Counter();self.stream=None
    def score(self,states):
        # Same CPU arrays and three H2D transfers, without a host barrier between copies.
        batch_cpu=batch(states,'cpu')
        n=len(states)
        self.seen[n]+=1
        if self.mode=='async' or self.seen[n]<3 or n>8:
            return (self.net(*(v.to('cuda',non_blocking=True) for v in batch_cpu))/.25).log_softmax(1)
        if n not in self.tables:
            if self.stream is None:self.stream=torch.cuda.Stream()
            args=tuple(t.cuda() for t in batch_cpu)
            s=self.stream;s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):answer=(self.net(*args)/.25).log_softmax(1)
            torch.cuda.current_stream().wait_stream(s)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=s):
                result=(self.net(*args)/.25).log_softmax(1)
            g.replay()
            require(torch.equal(answer,result),'graph forward')
            self.tables[n]=args,g,result
        args,g,result=self.tables[n]
        for x,y in zip(args,batch_cpu):x.copy_(y,non_blocking=True)
        g.replay()
        return result.clone()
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
            actions=old.exp().multinomial(1)
            result=torch.cat([actions.to(old.dtype),old.gather(1,actions)],1).tolist()
            keep=[]
            for i,v,(a,prob) in zip(active,views,result):
                action=int(a);paths[i].append((cache[v][0],action,prob))
                if rides[i].step(action)[1]:records[i]=rides[i].record()
                else:keep.append(i)
            active=keep
        return paths,records
def check():
    setup()
    from checkstream112 import normalized
    a='grpo-g4-grpo-s95002-family-fixed'
    cfg=blocks(read(X/'resolved.json')['registrations'][a])[0]
    plan=read(e(106)/'state-trace.json')
    base=read(F/'train-pools.json');fam=read(F/'family-frontier/train.json');w=archival('B12')
    directory=X/'checks/speed'/digest(Path(__file__))[:10]
    require((X/'checks/group/success.json').exists(),'anchor first')
    save(directory/'registration.json',dict(impl=seal_code([*SOURCE_CODE,Path(__file__)]),device=profile(torch),units=16,reference=plan[2]))
    expected=[json.loads(line) for p in sorted((e(106)/'A/generations').iterdir())[1:3] for line in (p/'groups.jsonl').read_bytes().splitlines()]
    result={}
    for mode in ('async','graph','baseline'):
        q,p=standard(cfg,base,fam,None);rows=rows_of(p)
        l=new_learner(w,cfg);h={};begin(q,cfg)
        fn=Forward(l,mode) if mode!='baseline' else NS['collect']
        t=time.monotonic();train,proof=sample_groups(l,q,h,cfg,rows,limit=16,collect=fn)
        elapsed=time.monotonic()-t
        state=full(l,q,h)
        require(all(all(z[k]==v for k,v in x.items()) for z,x in zip(train,expected,strict=True)),mode+' train')
        require(normalized(state)==plan[2]['parts'],mode+' state')
        out=dict(seconds=elapsed,speed=round(l.commands/elapsed,1),tape=sha(tape_text(train)),all=fingerprint(state),
                 graphs=len(getattr(fn,'tables',{})),probe=proof)
        result[mode]=out
        print(mode,elapsed,out['speed'],out['graphs'],out['all'],flush=True)
    require(len({o['all']+o['tape']+sha(pack(o['probe'])) for o in result.values()})==1,'mismatch')
    save(directory/'confirmed.json',result)
if __name__=='__main__':check()
