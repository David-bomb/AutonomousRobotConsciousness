"""Audit preconditions using cached training observations only. No updates, no selection."""
from align110 import *
HOME=Z/'assumptions'
def old_data(tag):
    root=F/'head-bank44'
    with np.load(filesame(root/'data.npz',read(oldfile(root/'result.json'))['data'])) as z:return {k:z[k]for k in z.files}
def restore_basis(e,net,a):
    t=e.torch
    x=old_data('W44')['head']
    tag='W44'
    folder=ROOT/tag
    with patch.object(views110,'bank',lambda k:'head-bank44'),patch.object(views110,'data',old_data):
        if not (folder/'receipt.json').exists():build(e,tag)
    rec=read(folder/'receipt.json')
    check(sha(x[:,544:].tobytes())==rec['local'],'local')
    if a=='hist':return t.from_numpy(x)
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].detach()))
    for j,h in enumerate(rec['sha']):
        with np.load(filesame(folder/(str(j)+'.npz'),h))as arr:
            args=[t.from_numpy(arr[k])for k in ['g','p','l']]
        for lo in range(0,len(args[0]),32):net(*(x[lo:lo+32]for x in args))
    hook.remove()
    return t.cat(captured)
def examine(e,a):
    t=e.torch
    units=read(oldfile(register('T46')))['units']
    check(units==[i for i,n in enumerate(read(oldfile(F/'head44/result.json'))['stats']['all']['hits']) if not n],'units')
    src=chosen('R45',a)
    orig=model(e,src,'cpu')
    f=ROOT/'T46'
    x=frozen(filesame(f/(a+'.pt'),read(f/(a+'.json'))['sha']))
    cached=restore_basis(e,orig,a)
    first=functions(e,'service_head_training','limited fresh',dict(policy=lambda p,d:model(e,p,d),LEADER=src.parent,UNITS=units))
    init=functions(e,'service_start_units','fresh',dict(UNITS=units,OFFSET=12.,INIT=first.fresh))
    initial=init.fresh(x)
    trained=model(e,output('T46',a)/'weights.pt','cpu')
    def assess(y):
        hits=(orig.head[0](y)[:,units]>0).sum(0)
        q=orig.head(y)
        zero=initial.head(y)
        final=trained.head(y)
        return dict(n=len(y),features=record(y),active={str(u):int(v)for u,v in zip(units,hits)if v>0},
            different_logits=int((q!=zero).any(1).sum()),max_absolute=float((q-zero).abs().max()),changed_without_training=int((q.argmax(1)!=zero.argmax(1)).sum()),
            changed_after_training=int((q.argmax(1)!=final.argmax(1)).sum()))
    result=dict(source=digest(src),code=digest(Z/'assumptions110.py'),starts=assess(x),native=assess(x[::8]),historical_cache=assess(cached),later=assess(cached[cached[:,623]==0]))
    bind(HOME/(a+'.json'),result)
    print(a,[(k,result[k]['different_logits'],result[k]['changed_without_training'],result[k]['changed_after_training'])for k in ('starts','native','historical_cache','later')],flush=True)
if __name__=='__main__':
    activate()
    e=runtime(setup())
    with e.torch.no_grad():
        for a in (*ARMS,*EXTRA):
            if (BR/('T46-'+a)/'closed.json').exists() and not (HOME/(a+'.json')).exists():examine(e,a)
