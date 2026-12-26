"""H-31. Reproduce the first full four-ride minibatch using the archived applied parameters.
Only new controls have a paired reference or a zero-preserving KL derivative. Never starts the historic driver.
"""
from scope112 import *
import cutlist112
import anchorcopy112 as source
import sources112 as s,stream112 as stream,retry112 as retry,seedtrack112 as seedtrack
from reissue112 import paired_read
from unittest.mock import patch
import copy,math
torch=s.torch
HERE=Path(__file__);ROOT=X/'checks/anchor-step'/digest(HERE)[:10]
OLD=retry.PARAM['criterion']
def stable(scores,ref,actions,old,adv,w,beta):
    """Same forward and analytic first gradient. Treat the second factor as constant for first derivatives."""
    logp=scores.log_softmax(1)
    actor,clipped=retry.PARAM['token_loss']('grpo',logp.gather(1,actions[:,None])[:,0],old,adv,w,1.)
    kl=(logp.exp()*(logp-ref).detach()).sum(1)
    return actor+beta*(w*kl).mean(),clipped
def matching(reference,beta,criterion):
    """Match the original actor's batch shape and order for the reference, including duplicate states."""
    def fit(learner,paths,adv,method):
        require(method=='grpo' and beta>0,'rule')
        total=sum(map(len,paths))
        rows=[(x,a,o,v,total/(len(paths)*len(path)))for path,v in zip(paths,adv,strict=True)for x,a,o in path]
        report=[];batch=learner.cfg['batch']
        for _ in range(2):
            learner.rng.shuffle(rows)
            for pos in range(0,len(rows),batch):
                part=rows[pos:pos+batch];states,a,o,v,w=zip(*part);t=retry.PARAM['tensors'](states)
                with torch.no_grad():teacher=(reference(*t)/.25).log_softmax(1)
                scores=learner.net(*t)/.25
                loss,clipped=criterion(scores,teacher,torch.tensor(a,device=scores.device),scores.new_tensor(o),
                    scores.new_tensor(v),scores.new_tensor(w),beta)
                learner.optim.zero_grad(set_to_none=True);loss.backward()
                report.append((float(loss.detach()),float(clipped),retry.PARAM['update'](learner)))
        return report
    return fit
def reference(l,weights):
    saved=s.globals_rng()
    ref=s.Navigator().cuda();ref.load_state_dict(weights);ref.requires_grad_(False).eval();s.apply_rng(saved)
    require(s.net_digest(l.net)==s.net_digest(ref),'start comparison')
    return ref
def distance(init,state):
    diff=torch.cat([(v.cpu().double()-init[k].double()).flatten()for k,v in state.items()])
    return dict(changed=int(diff.ne(0).sum()),maximum=float(diff.abs().max()),norm=float(diff.norm()))
def tape(k,n):
    t=s.tag(k,n);path=s.SIB/'A'/t
    sig,m,b=paired_read(s.SIB,t)
    folder=next(path.glob('gen-*/extra.json'))
    require(digest(folder)==sig['extra'],'metadata')
    return m,read(folder)['probe'],json.loads(b.splitlines()[0])
def run(data,k,setting):
    maps,donors,labels,sig=data
    rule=read(s.SIB/'registration.json')['spec']
    require(sig==rule['basis'],'bank')
    cfg=rule['programs'][k][0];n=cfg['budget'];b=retry.BETAS[cfg['course']]
    m,probe,g=tape(k,n)
    require(m['identity']['config']==cfg and m['identity']['parent']==donors['grpo'][0] and not any(g['adv']) and g['wins']==0,'first observed group')
    weights=donors['grpo'][1]
    q,rows=s.configure(cfg,maps,labels)
    with patch.object(stream,'seed_policy',seedtrack.seeded):l=s.new_learner(weights,cfg)
    getter=s.collector(l,cfg)
    saved=retry.PARAM['criterion'];trace=[];delta=[]
    first=copy.deepcopy(l.net.state_dict())
    initial={k:t.detach().cpu().clone()for k,t in first.items()}
    def record(scores,ref,*args):
        exact=scores.detach().log_softmax(1)
        gap=(exact-ref).abs()
        torch.set_grad_enabled(True)
        fn=stable if setting in ('stable','both')else OLD
        loss,clip=fn(scores,ref,*args)
        if not trace:
            z=scores.detach().clone().requires_grad_(True)
            checks={}
            for name_,target in [('reference',ref),('identical',exact)]:
                for kind,objective in [('reported',OLD),('centered',stable)]:
                    a,_=objective(z,target,*args)
                    grad,=torch.autograd.grad(a,z)
                    checks[name_+'-'+kind]=dict(value=float(a.detach()),grad=float(grad.norm()))
            trace.append(dict(width=len(scores),mismatch=int(gap.ne(0).sum()),peak=float(gap.max()),derivatives=checks))
        return loss,clip
    if setting in ('matched','both'):fit=matching(reference(l,weights),b,record)
    else:fit=s.fitter(cfg,weights)
    require(s.fast(l,cfg) is None,'registered optimizer')
    sel=s.selections(labels,rows,[],None)
    require(sel==read(s.SIB/'A'/'selection'/(s.tag(k,n)+'.json')),'eligibility')
    s.choose(q,cfg,sel)
    require(s.fingerprint(s.full(l,q,{}))==m['identity']['before'],'initial state')
    def after(*_):
        if not delta:delta.append(distance(initial,l.net.state_dict()))
    hook=l.optim.register_step_post_hook(after)
    with patch.dict(retry.PARAM,criterion=record):
        emitted,proof=s.sample_groups(l,q,{},cfg,rows,fit=fit,collect=getter,limit=1)
    hook.remove()
    require(saved is retry.PARAM['criterion'] and len(emitted)==1 and len(delta)==1 and len(trace)==1,'measurement')
    r=emitted[0]
    require(r['rides']==g['rides'] and r['task']==g['task'] and r['adv']==g['adv'] and r['applied']==g['applied']==2,'fixed exposure')
    if setting=='old':
        require(proof==probe and g==r,'archived gradient and group')
    if setting=='both':
        require(not trace[0]['mismatch'] and not any(r['norms'])and proof['before']==proof['after']==s.net_digest(l.net),'nonzero force')
    return dict(registered=m['semantic'],parent=donors['grpo'][0],beta=b,group=sha(pack(g['rides'])),first=proof,
        measured=trace[0],change=delta[0],norms=r['norms'],at_end=distance(initial,l.net.state_dict()),weights=s.net_digest(l.net),
        adam=s.fingerprint(l.optim.state_dict()),commands=g['commands'],updates=g['updates'])
def exact():
    # Fixed independent example. The actor component is retained in all comparisons.
    a=torch.arange(56,device='cuda').view(7,8).double()/13
    ref=(a.cos()*2).log_softmax(1); actions=torch.arange(7,device='cuda')
    old=a.log_softmax(1).gather(1,actions[:,None]).flatten()+.01
    adv=a[:,0].sin();w=torch.linspace(.2,1.8,7,dtype=torch.float64,device='cuda');z=(actions,old,adv,w,.05)
    y=a.requires_grad_(True)
    base,_=OLD(y,ref,*z);shift,_=stable(y,ref,*z)
    gb,=torch.autograd.grad(base,y);gs,=torch.autograd.grad(shift,y)
    v=float((gb-gs).abs().max());require(torch.equal(base,shift) and v<1e-14 and gb.norm()>0,'different objective')
    return v
def main():
    source.check('check')
    s.setup()
    names=[k for k in read(s.SIB/'registration.json')['spec']['order']if 'retry-anchor' in k]
    require(len(names)==2,'scope')
    settings=('old','matched','stable','both')
    key=s.pin(ROOT,dict(names=names,registration=digest(s.SIB/'registration.json'),initial='own B12, fresh Adam, 95002',
        comparison='one unmodified group of four, same actions, two optimizer steps; registered, matched shape only, centered gradient only, both',
        settings=settings,device=s.profile(torch),limits='No dev, no additional group, no change to consumers. First derivative only.'),
        [HERE,source.HERE,source.BASE/'manifest.json',Path(s.__file__),F/'anchored_grpo.py',F/'objectives.py',Path(retry.__file__)])
    data=s.payload(s.SIB,'A')
    result={'registration':key,'fp64':exact(),'runs':{}}
    for k in names:
        stats={}
        for setting in settings:
            r=run(data,k,setting);stats[setting]=r
            print(k[-3:],setting,r['norms'],r['measured']['mismatch'],r['change'],flush=True)
            save(ROOT/k/(setting+'.json'),r)
        require(len({x['group']for x in stats.values()})==1,'exposures')
        result['runs'][k]=stats
    save(ROOT/'verified.json',result)
    print(name(ROOT),result['fp64'])
if __name__=='__main__':main()
