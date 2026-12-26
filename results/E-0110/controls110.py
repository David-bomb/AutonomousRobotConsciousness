"""Two no-update dev controls and an isolated strict N49 audit without dev selection."""
from align110 import *
from compare_all110 import outcomes,numbers,diff
from verify_all110 import validate_trip
ROOTC=Z/'controls'
def one(e,k,a):
    t=e.torch
    orig='R45' if k=='T46' else 'RN49'
    src=chosen(orig,a)
    label='control_'+k+'-'+a
    folder=ROOTC/label
    units=read(oldfile(register('T46')))['units']
    if k=='T46':
        root=ROOT/'T46'
        x=frozen(filesame(root/(a+'.pt'),read(root/(a+'.json'))['sha']))
        init=functions(e,'service_head_training','limited fresh',dict(policy=lambda p,d:model(e,p,d),LEADER=src.parent,UNITS=units))
        zero=functions(e,'service_start_units','fresh',dict(UNITS=units,OFFSET=12.,INIT=init.fresh))
        net=zero.fresh(x).cuda()
        note='Initialization only, no Adam'
    else:
        net=model(e,src)
        collapse=functions(e,'service_linear48','collapse',dict(UNITS=units,OFFSET=4.)).collapse
        spare=collapse(net,read(oldfile(register(k)))['units'])
        check(len(spare)==8,'compression')
        note='Fold only, no teacher or direction'
    key=bind(folder/'registration.json',dict(phase=k,source=name(src),parent=digest(src),archive=digest(SEAL),profile=profile(t),driver=digest(Z/'controls110.py'),note=note))
    require_strict(t)
    info=dev(t,e.course,net,label,0,folder,key,dict(updates=0))
    path=Z/'frozen'/label/'0'
    before=outcomes(src.parent)
    after=outcomes(output(k,a))
    zero=outcomes(path)
    for row in lines(DEV):validate_trip(e.course,row,zero[row['name']])
    res=dict(control=numbers(path),before=numbers(src.parent),after=numbers(output(k,a)),effect=diff(before,zero),fit=diff(zero,after),score=info,registration=key)
    bind(folder/'closed.json',res)
    print(label,res['before']['score'],res['control']['score'],res['after']['score'],res['effect']['same_actions'],flush=True)
def n49(e):
    t=e.torch
    parent=donor('W48','hist')
    folder=ROOTC/'N49'
    base=BR/'N49-hist/16'
    saved=frozen(filesame(base/'state.pt',read(base/'receipt.json')['files']['state.pt']))
    r=read(oldfile(register('N49')))
    conf=read(oldfile(d('N49')/'fit.json'))
    task='eachnativefull'
    spec=functions(e,'service_radial47','score',dict(TEMP=.025))
    ops=functions(e,'service_turntune48','predict loss write',dict(T=.025,score=spec.score,ARMS=r['arms'],UNITS=r['units']))
    z=tx(t,data('W48'))
    action,beg,ret=fixed_returns(t,'W48',z)
    x=z['head'].cuda()
    ref=t.tensor(conf['coefficients'],device='cuda')
    key=bind(folder/'registration.json',dict(driver=digest(Z/'controls110.py'),source=digest(parent),budget=16,arm=task,registered=r['driver'],archive=digest(SEAL),
        goal='Verify that independent memory reconstruction + strict 16-step Adam matches the main strict control. Compare archived coefficients and final loss only.',profile=profile(t)))
    result=[]
    for i in [1,2]:
        setup(True)
        net=model(e,parent)
        units=r['units']
        panel=dict(x=x,q=net.head(x),h=net.head[0](x)[:,units],w=net.head[2].weight[:,units].T,prev=x[:,615:623],a=action.cuda(),b=beg.cuda(),reward=(ret.cuda(),),at=x[:,623]==1)
        def loss(u):return ops.loss([panel],u,task)
        v=t.zeros(7,8,device='cuda',requires_grad=True)
        opt=t.optim.Adam([v],lr=.005)
        track=[]
        for _ in range(16):
            opt.zero_grad(set_to_none=True)
            L=loss(v)
            L.backward()
            t.nn.utils.clip_grad_norm_([v],1.,error_if_nonfinite=True)
            opt.step()
            track.append(float(L.detach()))
        require_strict(t)
        ops.write(net,v.detach())
        orig=model(e,parent)
        ops.write(orig,ref)
        hist=frozen(w('N49'))['state']
        check(all(t.equal(hist[n],u.cpu())for n,u in orig.state_dict().items()),'Historical materialization')
        check(t.equal(v.cpu(),saved['learned']['theta']) and fingerprint(opt.state_dict())==fingerprint(saved['adam']),'N49 repeated coefficients')
        check(all(t.equal(saved['net'][n],u.cpu()) for n,u in net.state_dict().items()),'N49 net')
        path=folder/str(i)/'state.pt'
        if not path.exists():put(path,encode(dict(net=net.state_dict(),adam=opt.state_dict(),theta=v.detach(),cpu=t.get_rng_state(),cuda=t.cuda.get_rng_state(),numpy=np.random.default_rng(SEED).bit_generator.state,python=random.getstate(),n=16)))
        check(t.equal(frozen(path)['theta'],saved['learned']['theta']),'N49 readback')
        result.append(dict(state=digest(path),losses=track,adam=fingerprint(opt.state_dict()),weights=fingerprint(dict(net.state_dict())),theta=record(v),fixed_loss=float(loss(v.detach())),archived_loss=conf['loss'],
            archived_coefficients_strict_loss=float(loss(ref)),coefficients_max_abs=float((v.detach()-ref).abs().max()),historical_merge=True))
    bind(folder/'closed.json',dict(key=key,trials=result))
    print('N49',result[0]['fixed_loss'],result[0]['archived_loss'],result[0]['archived_coefficients_strict_loss'],flush=True)
if __name__=='__main__':
    activate()
    e=runtime(setup(True))
    if not (ROOTC/'N49/closed.json').exists():n49(e)
    for k in ('T46','E50'):
        for a in (*ARMS,*EXTRA):
            if not (ROOTC/('control_'+k+'-'+a)/'closed.json').exists():one(e,k,a)
