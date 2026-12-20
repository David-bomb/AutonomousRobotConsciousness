from fast112 import *
class Mini:
    """Only registered GRPO, 48 examples and the complete unmasked network. No RNG during capture."""
    def __init__(self,l):
        self.l=l;self.parameters=tuple(l.net.parameters())
        self.g=None;self.calls=0
        require(all(p.requires_grad for p in self.parameters),'unmasked')
    def compute(self,args):
        grids,geometry,local,actions,old,av=args
        scores=self.l.net(grids,geometry,local)/.25
        prediction=scores.log_softmax(1)[torch.arange(len(actions),device='cuda'),actions]
        a,w=av.T
        loss,fraction=objectives.token_loss('grpo',prediction,old,a,w,1.)
        grads=torch.autograd.grad(loss,self.parameters)
        return loss.detach(),fraction,grads
    def backward(self,part):
        states,actions,old=zip(*(r[:3] for r in part))
        args=(*batch(states,'cpu'),torch.tensor(actions),torch.tensor(old),torch.tensor([r[3:] for r in part]))
        require(len(part)==48 and args[-1].dtype==torch.float32 and args[3].dtype==torch.long,'batch')
        if self.g is None:
            self.data=tuple(t.cuda() for t in args);s=torch.cuda.Stream();self.s=s
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):check=self.compute(self.data)
            torch.cuda.current_stream().wait_stream(s)
            self.g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g,stream=s):
                self.answer=self.compute(self.data)
            self.g.replay()
            require(fingerprint(self.answer)==fingerprint(check),'backward mismatch')
        else:
            for x,y in zip(self.data,args):x.copy_(y,non_blocking=True)
            self.g.replay()
        self.calls+=1
        loss,fraction,grads=self.answer
        for p,g in zip(self.parameters,grads):p.grad=g
        return float(loss),float(fraction)
    def __call__(self,l,paths,adv,method):
        require(self.l is l and method=='grpo' and l.cfg['batch']==48,'loss')
        count=sum(map(len,paths));rows=[];stats=[]
        for path,a in zip(paths,adv,strict=True):
            weight=count/(len(paths)*len(path))
            rows.extend((*row,a,weight) for row in path)
        for _ in range(2):
            l.rng.shuffle(rows)
            for pos in range(0,len(rows),48):
                part=rows[pos:pos+48]
                l.optim.zero_grad(set_to_none=True)
                if len(part)==48:loss,frac=self.backward(part)
                else:
                    cur,old=objectives.logps(l,part)
                    a,w=cur.new_tensor([r[3:] for r in part]).T
                    x,c=objectives.token_loss(method,cur,old,a,w,1.)
                    x.backward();loss=float(x.detach());frac=float(c)
                stats.append((loss,frac,objectives.update(l)))
        return stats
def test():
    from checkstream112 import normalized
    setup()
    cfg=blocks(read(X/'resolved.json')['registrations']['grpo-g4-grpo-s95002-family-fixed'])[0]
    plan=read(e(106)/'state-trace.json');parent=archival('B12')
    base=read(F/'train-pools.json');fam=read(F/'family-frontier/train.json')
    directory=X/'checks/speed'/digest(Path(__file__))[:10]
    save(directory/'registration.json',dict(inputs=cfg,device=profile(torch),cut=16,reference=plan[2],code=seal_code([*SOURCE_CODE,Path(__file__),X/'fast112.py'])))
    ref=read(X/'checks/speed'/digest(X/'fast112.py')[:10]/'confirmed.json')['baseline']
    times={}
    for mode in ('graph','plain'):
        l=new_learner(parent,cfg)
        q,p=standard(cfg,base,fam,None);rows=rows_of(p);begin(q,cfg);h={}
        fn=Forward(l)
        fit=Mini(l) if mode=='graph' else objectives.fit
        allsteps=[]
        def see(opt,args,kwargs):
            allsteps.append(fingerprint([tuple(t.grad for t in l.net.parameters()),l.optim.state_dict(),l.net.state_dict()]))
        handle=l.optim.register_step_post_hook(see)
        t=time.monotonic();train,proof=sample_groups(l,q,h,cfg,rows,limit=16,collect=fn,fit=fit)
        elapsed=time.monotonic()-t;handle.remove();state=full(l,q,h)
        out=dict(elapsed=elapsed,calls=getattr(fit,'calls',0),probe=proof,tape=sha(tape_text(train)),all=fingerprint(state),gradients=allsteps)
        save(directory/(mode+'.json'),out)
        print(mode,elapsed,out['calls'],out['all'],len(allsteps),flush=True)
        require(normalized(state)==plan[2]['parts'],'old state')
        for k in ('probe','tape','all'):require(ref[k]==out[k],k)
        times[mode]=out
    require(times['graph']['gradients']==times['plain']['gradients'] and times['graph']['calls']>0,'step disagreement')
    save(directory/'confirmed.json',dict(steps=len(allsteps),captured=times['graph']['calls'],matched=True))
if __name__=='__main__':test()
