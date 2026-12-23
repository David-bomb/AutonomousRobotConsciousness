"""J. Isolated synthetic checks. The short real-data controls have their own registrations."""
from __future__ import annotations
import copy
import os
import sys
import scope113 as s
import jpolicy113 as j
import jtrain113 as tr
import jscore113 as sc
import session113 as st
import torch
import numpy as np

SEED=113091


def setup():
    return dict(seed=SEED,code=s.sources(*tr.FILES),base=s.BASE_CODE,archive=j.MANIFEST,
                proposal='J-first-01',cases=['projection','suffix','first wall','objective','flat Adam',
                'payload','restart','paired noise','guard','fixed commands'])


def verified(key):
    f=tr.CHECK
    sig=st.key(setup())
    s.check(s.digest(f)==key and s.digest(f.parent/'registration.json')==sig,'test authority')
    q=s.read(f)
    s.check(q['registration']==sig and q['profile']['strict'] and q['bad']==9 and q['fit_error']<1e-5
            and q['guards']==12 and q['zero_steps']==2 and q['nonzero']>0 and q['suffix']==0
            and q['replay'] and q['same_noise'] and q['reload'] and not q['external'],'tests')
    return q['profile']


def check():
    from lessons113 import Map,Ride
    api=j.legacy()
    q=j.parent(api,'RN49');u=j.parent(api,'U46')
    s.check(all(torch.equal(q.state_dict()[k],v)for k,v in u.state_dict().items()if k!='head.0.weight'),'parent')
    s.check(int((q.head[0].weight!=u.head[0].weight).sum())==7295,'differences')
    test=Map(dict(name='joint-synthetic',family='local',fuel=7,health=6,
                  grid=['#######','#A.F.B#','#..R..#','#######']))
    task=test.task()
    e=Ride(test,task)
    initial=e.view()
    s.check(not e.step(0)and e.view().moved is False and e.view().last_move==j.MOVES[0],'wall hit')
    post=e.view()
    e.step(1)
    after=e.view()
    t=j.batch(api,[initial,post,after])
    s.check(t[-1][0,79]==1 and t[-1][1,79]==0 and t[-1][2,79]==0,'start trigger')
    coef=torch.zeros(71,device='cuda')
    coef[8:]=.0625
    actor=j.add_head(j.parent(api,'RN49'),coef)
    opt=j.adam(actor)
    with torch.no_grad():
        actual=actor(*t)
        base=q(*t)
        s.check(torch.equal(actual[1:3],base[1:3]) and torch.equal(actual[0],base[0]+.5625*actor.head.axis),
                'sign or first trigger')
        s.check(torch.equal(actual[0],actual[3]),'padding')
    # Compare the linear solve with an independent CPU least-squares formulation.
    x=torch.randn(900,71,dtype=torch.float32,device='cuda');x[:,8]=x[:,9]
    y=torch.randn(900,8,dtype=torch.float32,device='cuda')
    p,b,residual=j.fit(x,y)
    z=x.double().cpu()
    a=torch.cat([z,torch.eye(71,dtype=z.dtype)*(.1**.5)])
    v=torch.cat([(y-y.mean(1,keepdim=True)).double().cpu(),z.new_zeros((71,8))])
    solution=torch.linalg.lstsq(a,v,driver='gels').solution.float()
    err=float((b.cpu()-solution).abs().max())
    s.check(err<1e-5 and torch.equal(p,(b[:,1]-b[:,3])*.5),'ridge')
    data=[(test,task)]*16
    sim=j.simulate(api,actor,q,data,j.SEED,0)
    same=j.simulate(api,actor,q,data,j.SEED,0)
    s.check(np.array_equal(sim[2],same[2]) and sim[3:]==same[3:]and torch.equal(sim[1],same[1]),'noise')
    s.check(not np.array_equal(j.noise(j.SEED,1),j.noise(j.SEED,0))and
            len({row.tobytes()for row in j.noise(j.SEED,1)})==4,'streams')
    # Force nonzero advantages on a synthetic batch to test the gradient.
    picks=np.tile([0,1,2,3],(16,1))
    original=j.batch(api,[initial]*16)
    def iteration(model,optimizer,rewards,n=16):
        with torch.no_grad():
            lp=(model(*original)[:n]/j.TEMP).log_softmax(-1)
        return j.update(model,optimizer,original,lp,picks[:n],[dict(actual_return=a)for a in rewards]*n)
    # The normalized weights sum to zero, cancelling the shared log-softmax term.
    with torch.no_grad():
        logits=actor(*original)[0]
        raw=torch.tensor([1.,0.,0.,0.],device='cuda')
        weights=(raw-raw.mean())/(raw.std(unbiased=False)+.0001)
        captured=[]
        def observe(layer,inputs,out):
            captured.append(out.detach()[0])
        hook1=actor.head[0].register_forward_hook(observe)
        actor(*original)
        hook1.remove()
        expected=-(weights@actor.head[2].weight[:4])/(4*j.TEMP)*(captured[0]>0)
        expected/=max(1.,expected.norm().item()+1.e-6)
    gradients=[]
    hook2=actor.head.shift.register_hook(lambda v:gradients.append(v.detach().clone()))
    one=iteration(actor,opt,[1.,0.,0.,0.])
    hook2.remove()
    observed=gradients[0]
    observed=observed/max(1.,observed.norm().item()+1.e-6)
    s.check(torch.allclose(expected,observed,atol=2e-6,rtol=2e-5)and expected.norm().item()>0.,'analytic gradient')
    s.check(sum(one['changes'])>0 and one['clipped'][0]==0. and
            abs(one['loss'][0])<1e-5 and one['log_gaps'][0]==0.,'objective')
    counts=dict(commands=64,groups=16,rides=64,waves=1,updates=2)
    tmp=copy.deepcopy(tr.capture(actor,opt,counts))
    tr.verify_payload(tmp,16,coef)
    fresh=j.add_head(j.parent(api,'RN49'),coef)
    reset=j.adam(fresh)
    signed=tr.parts(tmp)
    restored=tr.restore(tmp,signed,16,coef,fresh,reset)
    s.check(restored==counts and tr.parts(tr.capture(fresh,reset,counts))==signed,'load')
    zero=iteration(actor,opt,[0.]*4,4)
    after_reset=iteration(fresh,reset,[0.]*4,4)
    counts=dict(commands=80,groups=20,rides=80,waves=2,updates=4)
    tr.verify_payload(tr.capture(fresh,reset,counts),20,coef)
    tr.verify_payload(tr.capture(actor,opt,counts),20,coef)
    s.check(zero==after_reset and zero['norms']==[0.,0.] and
            tr.parts(tr.capture(actor,opt,counts))==tr.parts(tr.capture(fresh,reset,counts))
            and opt.state[actor.head.shift]['step'].item()==4,'flat Adam')
    with torch.no_grad():
        s.check(torch.equal(actor(*t)[1:3],base[1:3]),'changed continuation')
    j.invariant(actor,coef)
    bad=0
    for field,value in [('counts','waves'),('schedule','next'),('actions','ordinal'),('adam','step'),
                        ('adam','exp_avg_sq'),('net','head.shift'),('net','head.beta'),
                        ('net','head.0.weight'),('net','head.2.bias')]:
        item=copy.deepcopy(tmp)
        if field=='adam':
            state=item['adam']['state'][0]
            state[value].fill_(-2.)
        elif field=='net':
            item['net'][value].fill_(float('nan'))
        else:
            item[field][value]+=1
        try:
            tr.verify_payload(item,16,coef)
        except ValueError:
            bad+=1
    s.check(bad==9,'bad payload accepted')
    post=tr.parts(tr.capture(fresh,reset,counts))
    for name in tr.KEYS:
        wrong=dict(signed)
        wrong[name]='0'*64
        try:
            tr.restore(tmp,wrong,16,coef,fresh,reset)
        except ValueError:
            s.check(post==tr.parts(tr.capture(fresh,reset,counts)),'state changed on failure')
        else:
            raise ValueError('foreign generation accepted')
    used=0
    target=st.directory('probe-j-one')
    hook=j.guard_hook(target,tr.CHECK)
    for path in [target/'registration.json',target/'init/fit.pt',target/'trace.json',target/'blocks/0001/COMMIT',
                 target/'attempts/0001/end.json',tr.CHECK,tr.CHECK.parent/'registration.json',
                 *(j.ARCHIVE/p for p in ('manifest.json','seal.json',*j.FILES))]:
        for fn in (j.refuse,hook):
            fn('open',(str(path),'r',os.O_RDONLY))
    for path in [j.REFERENCE/'rn49-dev.json',j.ARCHIVE/'R48-weights.pt',j.ARCHIVE/'state.pt',
                 j.ARCHIVE/'unexpected.pt',st.directory('other')/'blocks/0001/weights.pt',
                 s.HERE/'scores/other/dev/outcomes.json',s.HERE/'design/j-reference/seal.json']:
        for fn in ((j.refuse,hook) if path.is_relative_to(j.ARCHIVE)or path.is_relative_to(j.REFERENCE)else (hook,)):
            try:
                fn('open',(str(path),'r',os.O_RDONLY))
            except PermissionError:
                used+=1
    s.check(used==12,'isolation')
    pairs=[('artificial',task)]
    t1=sc.rides(api,actor,pairs)
    t2=sc.rides(api,actor,pairs,fixed=t1['traces'])
    s.check(t1==t2 and not s.READS,'replay or external data')
    return dict(suffix=0,bad=bad,fit_error=err,residual=residual,guards=used,replay=True,reload=True,
                zero_steps=2,nonzero=sum(a>0 for a in one['norms']),same_noise=True,external=False)


def run(h):
    s.check(h==st.key(setup())and not os.path.lexists(tr.CHECK.parent),'request')
    j.archive()
    s.ticket(tr.CHECK.parent/'registration.json',setup())
    profile=s.setup(SEED)
    result=check()
    s.check(st.key(setup())==h and not s.READS,'mutation')
    key=s.put(tr.CHECK,dict(registration=h,profile=profile,**result))
    s.check(verified(key)==profile,'synthetic proof')
    print('verified',key,result,flush=True)


if __name__=='__main__':
    command,*args=sys.argv[1:]
    s.install('test' if command=='check' else 'report')
    if command=='preview':
        print(st.key(setup()))
    else:
        s.check(command=='check','mode')
        run(*args)
