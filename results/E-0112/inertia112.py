"""M-21. Reload a paired snapshot, issue a fresh suffix, isolate Adam's zero steps.
No dev and no action injection. This directory is never a weight donor.
"""
from scope112 import *
import atomic112 as locks,stream112 as learn,sources112 as src,safeexec112 as guards
import torch,copy,collections
HERE=Path(__file__);ROOT=X/'checks/zero-momentum'/digest(HERE)[:10]
KEY='grpo-g16-grpo-s95002-obstacle-bridge'
BASE=X/'first'
SIZES=(65536,262144)
def checkpoint(s,n):
    return learn.fetch(BASE,s,KEY+'-'+str(n),'groups',n)
def config():
    p=read(BASE/'registration.json');pair={}
    require(p['spec']['device']==learn.profile(torch),'profile')
    for f,h in p['source'].items():require(digest(D/f)==h,'registration')
    for n in SIZES:
        a,b=[checkpoint(s,n)for s in 'AB']
        require(learn.receipt(a[0])==learn.receipt(b[0]) and a[2]==b[2],'paired')
        pair[str(n)]=learn.receipt(a[0])
    spec=dict(device=p['spec']['device'],registration=digest(BASE/'registration.json'),layout=read(src.LAYOUT/'verified.json')['raw'],
        donor=pair,scope='read released source A, compare independent replay to A+B, zero updates on isolated copies, no dev',
        actor=KEY,control=[263,264,265,266,267],seed=95002,archive=digest(A/'seal.json'))
    deps=([HERE,Path(locks.__file__),Path(learn.__file__),Path(src.__file__),*guards.inputs(),guards.proof(guards.TEST),X/'dependencies.json'])
    return learn.pin(ROOT,spec,deps),spec
def drift(a,b):
    require(a.keys()==b.keys(),'shapes')
    d=torch.cat([(b[k].detach().cpu().double()-t.detach().cpu().double()).flatten()for k,t in a.items()])
    return dict(nonzero=int((d!=0).sum()),n=d.numel(),highest=float(d.abs().max()),l2=float(d.norm()))
def digest_pair(l):
    return dict(weights=learn.net_digest(l.net),adam=learn.fingerprint(l.optim.state_dict()),updates=l.updates)
def moments(l):
    parts=l.optim.state_dict()['state']
    require(len(parts)==10 and {int(v['step']) for v in parts.values()}=={l.updates},'optimizer clock')
    out={}
    for k in ('exp_avg','exp_avg_sq'):
        a=torch.cat([v[k].detach().cpu().double().flatten()for v in parts.values()])
        out[k]=dict(digest=learn.fingerprint(a),l2=float(a.norm()),nonzero=int((a!=0).sum()),maximum=float(a.abs().max()))
    return out
def probe(l,gradient):
    pre=digest_pair(l);old=learn.tensor_tree(l.net.state_dict())
    with torch.enable_grad():
        cp=locks.shell(l)
        require(digest_pair(cp)==pre,'copy')
        for n,p in cp.net.named_parameters():p.grad=gradient[n].detach().clone()
        cp.optim.step();cp.updates+=1
    require(digest_pair(l)==pre,'mutation of probe source')
    return dict(after=digest_pair(cp),change=drift(old,cp.net.state_dict()))
def run():
    learn.setup()
    reg,spec=config()
    opens=[*src.layout_files('A'),BASE/'registration.json',X/'dependencies.json']
    for n in SIZES:opens.extend(learn.parent_files(BASE,'A',KEY+'-'+str(n)))
    used=learn.fresh_only(ROOT,opens)
    m,st,tape,_=checkpoint('A',SIZES[0])
    require(learn.receipt(m)==spec['donor']['65536'],'carrier')
    f=read(BASE/'registration.json')['spec']
    c1,c=f['programs'][KEY]
    maps,v=src.bundle(src.LAYOUT,'A')
    require(v['raw']==spec['layout'],'maps')
    src.custom_recent();q,rows=src.configure(c1,maps,None);src.choose(q,c1,None)
    l=learn.new_learner(st['net'],c1)
    old_hash=learn.fingerprint(st)
    with guards.install():h=locks.install_safe(l,q,copy.deepcopy(st))
    src.choose(q,c,None)
    expected=read(BASE/'A'/(KEY+'-262144')/'contract.json')
    require(expected['before']==learn.fingerprint(learn.full(l,q,h))and expected['config']==c and
        expected['prefix']==sha(tape) and expected['parent']==m['semantic'] and expected['tasks']==sha(pack(rows)),'conditions')
    fitter=src.fast(l,c);getter=src.collector(l,c)
    require(expected['options']['fit']==type(fitter).__name__=='Mini' and c['method']=='grpo','fit')
    stats={};shadow=None;grad=None;prior=None
    def audit_fit(model,paths,adv,method):
        nonlocal grad,shadow,prior
        values=fitter(model,paths,adv,method)
        if q.i not in spec['control']:return values
        index=str(q.i);here=digest_pair(model)
        net=learn.tensor_tree(model.net.state_dict())
        item=dict(actual=here,norms=moments(model),delta=drift(prior,net) if prior else None,steps=len(values),
              max_gradient=max(g[-1]for g in values),advantages=adv,commands=sum(map(len,paths)))
        if q.i==263:
            require(values[-1][-1]>0 and any(adv),'need signal at 263')
            grad={n:p.grad.detach().clone() for n,p in model.net.named_parameters()}
            require(any(t.count_nonzero().item()>0 for t in grad.values()),'no recovered gradient')
            shadow=locks.shell(model)
            require(digest_pair(shadow)==here,'initial state')
            for p in shadow.net.parameters():p.grad=torch.zeros_like(p)
        else:
            require(shadow is not None and not any(adv) and not any(u[-1]for u in values),'nonzero signal')
            for _ in values:
                shadow.optim.step()
                shadow.updates+=1
            require(here==digest_pair(shadow),'zero-vector control mismatch')
            item['same_as_zero_gradient']=True
        if q.i in (266,267):
            item['one_fixed_gradient']=probe(model,grad)
        prior=net;stats[index]=item
        print(learn.utc(),index,item['steps'],item['delta'],flush=True)
        return values
    handle=src.temperature(l,c)
    try:out,start=learn.sample_groups(l,q,h,c,rows,collect=getter,fit=audit_fit,verbose=True)
    finally:
        if handle:handle.remove()
    require(list(map(int,stats))==spec['control']and learn.fingerprint(st)==old_hash,'window')
    now=learn.full(l,q,h);raw=tape+learn.tape_text(out)
    ref,state,expected_tape,info=checkpoint('A',SIZES[1])
    require(learn.receipt(ref)==spec['donor']['262144'] and expected_tape==raw and start==info['probe'],'replay')
    require(learn.fingerprint(now)==learn.fingerprint(state),'weights and optimizer history')
    require(len(out[-1]['rides'])==16 and out[-1]['wins']==0 and q.i==267,'last group')
    dep=read(X/'dependencies.json')
    consumers=[a for a,r in dep['candidates'].items()if KEY in r['parents']]
    named=[k for k,r in dep['main'].items()if KEY in r['path']or KEY==r.get('parent')]
    require(not consumers and not named,'unreviewed child')
    result=dict(registration=reg,proof=learn.receipt(ref),final=learn.fingerprint(now),records=sha(raw),first_update=start,
       evidence=stats,probe_gradient=learn.fingerprint(grad),optimizer_updates=int(l.updates),donor_updates=m['end']['updates'],
       final_actions=sum(r['steps']for r in out[-1]['rides']),zero_tail=sum(v['steps']for k,v in stats.items()if k!='263'),
       direct_children=consumers,named_in_chain=named,reads=sorted(used),status='fixed data and model trajectory, no quality measurement')
    save(ROOT/'verified.json',result)
    print(name(ROOT),result['zero_tail'],result['proof']['key'])
if __name__=='__main__':run()
