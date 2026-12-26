"""M-18. Same-weights likelihoods, before any update of the current sampled group.
Recompute the original six-group prefix in an isolated process and validate the tape.
"""
import providers112 as train,stream112 as streams,fast112 as fast,copy,random
import preserve112 as ledger
from scope112 import *
import torch
HERE=Path(__file__)
ROOT=X/'checks/hinge-first'/digest(HERE)[:10]
KEY='return-mc'
NAME='llds-g32-return-mc-s95002-leader-transfer'
TAG=NAME+'-65536'
def numbers(t):
    x=t.detach().flatten()
    return dict(n=x.numel(),neg=int((x<0).sum()),pos=int((x>0).sum()),zero=int((x==0).sum()),min=float(x.min()),max=float(x.max()),digest=streams.fingerprint(x))
def delta_state(before,net):
    x=torch.cat([(p.detach()-b).flatten()for p,b in zip(net.parameters(),before,strict=True)])
    return dict(weight=streams.net_digest(net),shift=numbers(x))
def dnorm(grad):
    return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g)for g in grad])))
class Diagnostic(fast.Forward):
    def __init__(self,l):
        super().__init__(l)
        self.calls=0;self.probes={}
    def score(self,states):
        value=super().score(states)
        if self.calls>=5:self.evidence.append((states,value.detach().clone()))
        return value
    def __call__(self,l,row,group):
        self.calls+=1;self.evidence=[]
        return super().__call__(l,row,group)
    @torch.no_grad()
    def same_logits(self):
        cache={};diff=[];widths=[]
        for states,reference in self.evidence:
            args=fast.batch(states,'cpu')
            logits=(self.net(*(v.to('cuda',non_blocking=True)for v in args))/.25).log_softmax(1)
            diff.append((logits-reference).flatten())
            widths.append(len(states))
            for s,z,r in zip(states,logits,reference,strict=True):
                cache[id(s)]=(len(states),z,r)
        return cache,dict(difference=numbers(torch.cat(diff)),widths=widths)
    def inspect(self,l,paths,adv):
        require(not any(adv) and len(adv)==32,'different group')
        before=streams.fingerprint(streams.capture(l))
        byid,check=self.same_logits()
        count=sum(map(len,paths));rows=[(*rec,a,count/(len(paths)*len(path)))for path,a in zip(paths,adv,strict=True)for rec in path]
        rng=random.Random(1);rng.setstate(l.rng.getstate());rng.shuffle(rows)
        part=rows[:l.cfg['batch']]
        require(len(part)==48,'shape')
        source=[byid[id(z)]for z,*_ in part]
        actual,old=train.objectives.logps(l,part)
        action=[v[1]for v in part]
        same=torch.stack([r[a]for (_,r,_),a in zip(source,action,strict=True)])
        saved=torch.stack([r[a]for (_,_,r),a in zip(source,action,strict=True)])
        require(torch.equal(saved,old),'tape scores')
        a,w=actual.new_tensor([v[3:]for v in part]).T
        obj=train.objectives.token_loss
        loss=obj('llds',actual,old,a,w,1.)[0]
        basic=obj('grpo',actual,old,a,w,1.)[0]
        aligned=obj('llds',actual,actual.detach(),a,w,1.)[0]
        gradient=torch.autograd.grad(loss,actual,retain_graph=True)[0]
        rawdiff=actual.detach()-old
        require(torch.equal(gradient,torch.where(rawdiff<0,-torch.full_like(old,.2/48),torch.zeros_like(old))) or
                torch.allclose(gradient,torch.where(rawdiff<0,-torch.full_like(old,.2/48),torch.zeros_like(old)),atol=1.e-9,rtol=0),'hinge')
        grads=[torch.autograd.grad(x,list(l.net.parameters()),retain_graph=True) for x in (basic,aligned,loss)]
        norm=[dnorm(v)for v in grads]
        require(norm[0]==norm[1]==0.,'null comparison')
        ref=[p.detach().clone()for p in l.net.parameters()]
        temp=copy.deepcopy(l.net)
        opt=torch.optim.Adam(temp.parameters(),lr=l.optim.param_groups[0]['lr'])
        opt.load_state_dict(copy.deepcopy(l.optim.state_dict()))
        for p in temp.parameters():p.grad=torch.zeros_like(p)
        opt.step()
        momentum=delta_state(ref,temp)
        require(streams.fingerprint(streams.capture(l))==before,'mutated model or RNG')
        detail=dict(current=before,updates=l.updates,prior_count=count,original_shape=check,action=action,
             widths=[t[0]for t in source],original_selected=numbers(same-old),training_shape=numbers(rawdiff),
             same_values=same.tolist(),old_values=old.tolist(),training_values=actual.detach().tolist(),
             losses=[float(v.detach())for v in (basic,aligned,loss)],norms=norm,derivative=gradient.tolist(),
             gradient_hash=streams.fingerprint(grads[-1]),zero_gradient_adam=momentum)
        return detail,ref
    def fit(self,l,paths,adv,method):
        if self.calls<5:return train.objectives.fit(l,paths,adv,method)
        entry,ref=self.inspect(l,paths,adv)
        def after(opt,args,kwargs):
            if 'observed_adam'not in entry:
                entry['observed_adam']=delta_state(ref,l.net)
        handle=l.optim.register_step_post_hook(after)
        try:data=train.objectives.fit(l,paths,adv,method)
        finally:handle.remove()
        require(data[0][2]==entry['norms'][-1]and data[0][0]==entry['losses'][-1],'first actual loss/gradient')
        self.probes[self.calls]=entry
        print(self.calls,entry['training_shape'],entry['norms'],entry['zero_gradient_adam']['shift']['zero'],entry['observed_adam']['shift']['zero'],flush=True)
        return data
def run():
    train.setup()
    root=train.PROVIDERS/KEY
    reg,spec=train.registered_spec(root)
    require(read(root/'verified.json')['registration']==reg,'branch')
    v,b,tape,stats=train.fetch(root,'A',TAG,'groups',65536)
    u,c,other,cstats=train.fetch(root,'B',TAG,'groups',65536)
    require(train.receipt(v)==train.receipt(u)and tape==other and stats==cstats,'unpaired reference')
    m,s=train.source_receipt(train.parent_point(KEY),'A')[:2]
    require(train.receipt(m)==spec['initial'],'start')
    layout,manifest=train.bundle(train.LAYOUT,'A')
    require(manifest['raw']==spec['layout'],'course')
    cfg=v['identity']['config'];q,rows=train.before16(layout,cfg)
    ref=[json.loads(line)for line in tape.splitlines()[:6]]
    pin=train.pin(ROOT,dict(parent=spec['initial'],context=reg,record=sha(pack(ref)),config=cfg,
      limits='6 original groups only; earlier actions and norms exact. No original intermediate tensor snapshot after groups 5 or 6.',
      scope='Shape replay, zero advantage, matched likelihood and zero-gradient Adam at first minibatches of 5 and 6. No transfer.',device=train.profile(torch)),
      [HERE,Path(ledger.__file__),ledger.ROOT/'providers.json',root/'registration.json',root/'verified.json',*train.P_CODE])
    l=train.new_learner(s['net'],cfg)
    require(streams.net_digest(l.net)==cfg['initial_tensors']==m['weights']and not l.optim.state,'initial learner')
    require(v['identity']['before']==streams.fingerprint(streams.full(l,q,{})),'initial state')
    sample=Diagnostic(l)
    hooks=streams.NS['training_temperature'](l.net,cfg.get('temperature',.25))
    try:out,start=streams.sample_groups(l,q,{},cfg,rows,collect=sample,fit=sample.fit,limit=6)
    finally:
        if hooks:hooks.remove()
    require(start==stats['probe'],'first gradient/moments')
    require(pack(out)==pack(ref),'commands, returns or training quantities differ')
    proof=dict(registration=pin,groups=6,end=out[-1]['commands'],updates=out[-1]['updates'],
      first_update=start,record=sha(pack(out)),probes=sample.probes,last_state=streams.fingerprint(streams.full(l,q,{})))
    save(ROOT/'verified.json',proof)
    print(name(ROOT),proof['end'],proof['updates'],flush=True)
if __name__=='__main__':run()
