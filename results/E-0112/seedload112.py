"""M-12/M-17. Check early transfers used by M-04 before installing an optimizer, and detach its numeric clocks."""
from scope112 import *
import cutlist112,safeexec112 as guards,early112 as src,contextlib,copy
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/seed-transfer'/digest(ENTRY)[:10]
sandbox=guards.online_guard.atomic112
APPLY=src.apply
def checked(l,st,weights_only=False):
    a=src.fingerprint(st)
    if not weights_only:guards.online_guard.moment_dimensions(l,st)
    sandbox.check_live(l,st,weights_only=weights_only)
    APPLY(l,st,weights_only)
    if not weights_only:
        for i,v in l.optim.state_dict()['state'].items():
            for n in ('step','exp_avg','exp_avg_sq'):
                one,two=v[n],st['adam']['state'][i][n]
                require(one.device!=two.device or one.data_ptr()!=two.data_ptr(),'shared Adam buffer')
    require(src.fingerprint(st)==a,'input changed')
def components():
    return [ENTRY,Path(src.__file__),Path(sandbox.__file__),Path(cutlist112.__file__),*guards.inputs(),guards.proof(guards.TEST)]
@contextlib.contextmanager
def install():
    require(src.apply is sandbox.storage.apply is APPLY,'loader reference')
    with guards.install(),patch.object(src,'apply',checked):
        yield
def get(k):
    root=src.ROOT/'A'/k;contract=read(root/'contract.json')
    m,st,_,_=src.load(root,contract)
    require(m['semantic']==read(src.ROOT/'sync/A'/(k+'.json'))['key']and
        contract['registration']==digest(src.ROOT/'registration.json'),'original state')
    return m,st
def probe():
    src.setup()
    data={};refused=[]
    for k in ('S1','U80','Lambda6','low5','normal5','B12'):
        proof,st=get(k);only=k=='Lambda6'
        def actor():
            src.setup()
            if k in ('S1','U80'):return src.model('sarsa',trace=k=='U80')
            return src.model('grpo')
        baseline=actor();old=copy.deepcopy(st)
        APPLY(baseline,old,only)
        count=sum(v['step'].device==old['adam']['state'][i]['step'].device and
            v['step'].data_ptr()==old['adam']['state'][i]['step'].data_ptr()for i,v in baseline.optim.state_dict()['state'].items())
        initial=src.fingerprint(src.capture(baseline))
        with install():
            test=actor()
            if k in ('U80','low5'):
                for label in ('variance','unknown-key','tail','generator'):
                    x=copy.deepcopy(st)
                    if label=='variance':next(iter(x['adam']['state'].values()))['exp_avg_sq'].flatten()[0]=-1
                    elif label=='unknown-key':x['adam']['state'][9999]=next(iter(x['adam']['state'].values()))
                    elif label=='tail':x['net'][list(x['net'])[-1]]=src.torch.ones(1)
                    else:x['rng']['random']=(3,(2,3),None)
                    before=src.fingerprint(src.capture(test))
                    try:src.apply(test,x)
                    except (RuntimeError,ValueError,TypeError,KeyError,IndexError):
                        require(src.fingerprint(src.capture(test))==before,'mutation after refusal')
                        refused.append([k,label])
                    else:raise ValueError('accepted '+label)
            src.apply(test,st,only)
            require(initial==src.fingerprint(src.capture(test))and proof['weights']==src.net_digest(test.net),'optimizer or network changed')
            before=src.fingerprint(st)
            for t in test.optim.state.values():t['step'].add_(1)
            require(src.fingerprint(st)==before,'live clock affected source')
            data[k]=dict(weights_only=only,weights=proof['weights'],snapshot=proof['semantic'],installed=initial,
                         legacy_shared=count,guarded_shared=0,clocks=len(test.optim.state))
    require(len(refused)==8,'negative set')
    print(name(BASE),save(BASE/'verified.json',dict(code={name(q):digest(q)for q in components()},cases=data,refused=refused)),
        [(k,t['legacy_shared'],t['clocks'])for k,t in data.items()],len(refused))
if __name__=='__main__':probe()
