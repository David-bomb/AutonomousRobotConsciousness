"""Re-estimate actor-dependent quantities on common recorded training panels; apply original fitted masks."""
from views110 import *
def tx(t,z):return {k:t.from_numpy(v) for k,v in z.items()}
def load(e,tag,a,p):
    z=data(tag)
    x,meta=features(e,tag,a,p,z)
    q=tx(e.torch,z)
    q['head']=x
    return q,meta
def fixed_returns(t,tag,z):
    loc=F/{'A47':'all46','S47':'near47','W48':'post48/0','E50':'post176/eachnativefull'}[tag]
    receipt=read(oldfile(loc/'result.json'))
    file=filesame(loc/'returns.npy',receipt['data'])
    r=t.tensor(np.load(file,allow_pickle=False))
    i,a=z['index'],z['action']
    beg=t.where(z['step']==0)[0]
    check(t.equal(i[beg],t.arange(960)) and t.equal(z['step'],t.arange(len(i))-beg[i]),'prefix')
    end=t.cat([beg[1:]-1,t.tensor([len(i)-1])])
    if tag=='A47':
        records=F/'entry46/native'
        tapes={v['name']:v for f,h in read(oldfile(records/'result.json'))['files'].items() for v in read(filesame(records/f,h))}
        w=t.tensor([tapes[row['name']]['actual_return'] for row in rows_of(tag)])
        check((w>0).sum()==361 and (r>0).sum()==3477 and not r[z['won']>0].any() and not r.gather(1,a[:,None]).any(),'A47 labels')
        r[end,a[end]]=w
    if tag=='S47':
        wins=z['won']>0
        v=r.clone()
        v[wins]=0
        v[wins,a[wins]]=r[wins,a[wins]]
        r=v
    w=r[end,a[end]]
    check(int((w>0).sum())=={'S47':364,'A47':361,'W48':373,'E50':389}[tag] and t.equal(w[i]>0,z['won']>0),tag)
    check(int(r.gather(1,a[:,None]).count_nonzero())==int((w>0).sum()) and t.isfinite(r).all(),tag)
    return a,beg[i],r
def start(e,k,a,p,r):
    t=e.torch
    z,m=load(e,k,a,p)
    x=z['head']
    unit=r['units']
    base=model(e,p,'cpu')
    q=t.cat([base.head(v) for v in x.split(32)])
    inactive=(base.head[:2](x)[:,unit].amax(0)==0)
    if a=='hist':check(t.equal(q,z['q']) and inactive.all(),'Start cache')
    s=functions(e,'service_turn_start_train','sample',dict(ARMS=r['arms']))
    target=functions(e,'service_window_returns','target objective')
    lab=target.target(q,z['r'],8).cuda()
    first=functions(e,'service_head_training','limited fresh',dict(policy=lambda p,d:model(e,p,d),LEADER=p.parent,UNITS=unit))
    init=functions(e,'service_start_units','fresh',dict(UNITS=unit,OFFSET=12.,INIT=first.fresh))
    net=init.fresh(x).cuda()
    x=x.cuda()
    opt=t.optim.Adam(net.parameters(),lr=r['lr'])
    rng=np.random.default_rng(SEED)
    def step(i):
        u=s.sample(rng,None,'rotate')
        idx=t.as_tensor(u,device='cuda')
        loss=target.objective(net.head(x[idx]),lab[idx])
        return u,*grad(t,opt,loss,net.parameters())
    return SimpleNamespace(optim=opt,rng=rng,step=step,materialize=lambda:net,data=dict(panel=m,labels=record(lab),rows=len(x),batch=96,
        orientations=4,lr=r['lr'],inactive=int(inactive.sum()),mismatched_actions=int((q.argmax(1)!=z['q'].argmax(1)).sum())))
def angle(e,k,a,p,r):
    from policy_impl import MOVES
    t=e.torch
    z,m=load(e,k,a,p)
    x=z['head']
    cfg=dict(COLUMNS=r['columns'],TEMP=.025,MOVES=MOVES,ARMS=r['arms'],SETS=r.get('terms'),TYPES=dict(goal=2,wall=5,fuel=5,repair=5,turn=5))
    az=functions(e,'service_azimuth46' if k=='A47' else 'service_radial47','basis change score delta_from',cfg)
    if k=='A47':
        idx=functions(e,'service_azimuth46','design',cfg).design('window').cuda()
        temp=.025
    else:
        idx=functions(e,'service_symmetry47','design',dict(base=SimpleNamespace(MOVES=MOVES),SETS={'angle':5},ARMS={'angle':15})).design('angle').cuda()
        temp=.04
    source_net=model(e,p,'cpu')
    h,project=az.basis(source_net,x)
    mismatch=int((source_net.head(x).argmax(1)!=z['action']).sum())
    if a=='hist':check(mismatch==0,'Actor')
    args=tuple(v.cuda() for v in fixed_returns(t,k,z))
    net=model(e,p)
    x,h,project=x.cuda(),h.cuda(),project.cuda()
    gain=t.zeros(15,device='cuda',requires_grad=True)
    opt=t.optim.Adam([gain],lr=r['lr'])
    full=np.arange(len(x),dtype='<i8')
    def step(i):
        loss=-az.score(az.change(x,h,net,az.delta_from(project,idx,gain)),*args,temp=temp)
        return full,*grad(t,opt,loss,[gain])
    def materialize():
        out=model(e,p)
        delta=az.delta_from(project,idx,gain.detach())
        out.head[0].weight[:,r['columns']]+=delta
        check(t.allclose(out.head(x),az.change(x,h,net,delta),atol=2.e-5),'Projection')
        return out
    return SimpleNamespace(optim=opt,step=step,learned=lambda:dict(gain=gain.detach()),materialize=materialize,
        data=dict(panel=m,projection=record(project),rows=len(x),lr=r['lr'],temp=temp,actions=record(args[0]),returns=record(args[2]),
            mismatch=mismatch,kind='all recorded prefixes' if k=='A47' else 'rescue only on failures; R46 not loaded for this condition'))
def wake(e,k,a,p,r):
    t=e.torch
    z,m=load(e,'W48',a,p)
    net=model(e,p)
    x=z['head'].cuda()
    h=net.head[0](x)[:,r['units']]
    src=dict(idx=z['index'].cuda(),prev=x[:,615:623],h=h)
    spec=functions(e,'service_wake48','candidates set_weights',dict(UNITS=r['units'],GROUPS=r['groups'],RATES=r['rates']))
    options=spec.candidates(src,'all')
    config=read(oldfile(d(k)/'config.json'))['synthesis']
    choices=[next(c for c in options if all(c[n]==o[n]for n in ('g','dirs','unit','rate','j')))for o in config]
    err=max(abs(c['shift']-o['shift'])for c,o in zip(choices,config))
    if a=='hist':check(err<1e-5,err)
    meta=dict(panel=m,rows=len(x),selection='all7 fixed unit and rate. Recomputed quantiles on the original 768 train maps',
        choices=choices,shift_max_change=err,active_later=int((h[x[:,623]==0]>0).any(1).sum()),mismatch=int((net.head(x).argmax(1).cpu()!=z['action']).sum()))
    spec.set_weights(net,choices)
    return SimpleNamespace(optim=None,materialize=lambda:net,data=meta)
def tune(e,k,a,p,r):
    t=e.torch
    z,m=load(e,'W48',a,p)
    net=model(e,p)
    x=z['head'].cuda()
    units=r['units']
    action,b,v=(q.cuda() for q in fixed_returns(t,'W48',z))
    values=[dict(x=x,q=net.head(x),h=net.head[0](x)[:,units],w=net.head[2].weight[:,units].T,prev=x[:,615:623],a=action,b=b,reward=(v,),at=x[:,623]==1)]
    score=functions(e,'service_radial47','score',dict(TEMP=.025)).score
    spec=functions(e,'service_turntune48','predict loss write',dict(T=.025,score=score,ARMS=r['arms'],UNITS=units))
    theta=t.zeros(7,8,device='cuda',requires_grad=True)
    opt=t.optim.Adam([theta],lr=r['lr'])
    full=np.arange(len(x),dtype='<i8')
    def step(i):return full,*grad(t,opt,spec.loss(values,theta,'eachnativefull'),[theta])
    def materialize():
        result=model(e,p)
        spec.write(result,theta.detach())
        check(t.allclose(result.head(x),spec.predict(values[0],theta.detach()),atol=2e-5),'Effect')
        return result
    return SimpleNamespace(optim=opt,step=step,materialize=materialize,learned=lambda:dict(theta=theta.detach()),
        data=dict(panel=m,rows=len(x),lr=r['lr'],returns=record(v),arm=r['arms']['eachnativefull'],mismatch=int((values[0]['q'].argmax(1)!=action).sum())))
