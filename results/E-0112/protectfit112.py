"""M-16. Preflight complete offline transfers on a detached recipient. Validate semantic moment shapes before load."""
from returns112 import *
import offline112 as training,returns112 as returns
SOURCE=Path(__file__)
TEST=X/'checks/offline-destination'/digest(SOURCE)[:10]
normal=Fitting.restore
monte=ReturnFit.restore
def validate(receiver,st):
    verify_off(st)
    live=receiver.state()
    require(live.keys()==st.keys()and all(live[k].keys()==st[k].keys() for k in live),'offline schema')
    reference=live['net']
    for key,u in reference.items():
        v=st['net'][key]
        require(torch.is_tensor(v)and u.shape==v.shape and u.dtype==v.dtype and bool(torch.isfinite(v).all()),'network dimensions/value')
    containers=st['adam']['param_groups'];history=st['adam']['state']
    require(containers==live['adam']['param_groups'],'optimizer configuration')
    params={i:t for gs,group in zip(containers,receiver.optim.param_groups,strict=True)for i,t in zip(gs['params'],group['params'],strict=True)}
    n=st['counters']['updates']
    require(type(n)==int and n>=0 and st['counters']['draws']>=n and st['history']['nonzero']<=n,'counter integrity')
    require(set(history)==(set(params)if n else set()),'moment coverage')
    for key,slot in history.items():
        param=params[key]
        require(set(slot)=={'step','exp_avg','exp_avg_sq'} and slot['step'].ndim==0 and float(slot['step'])==n,'moment clock')
        for k in ('exp_avg','exp_avg_sq'):
            value=slot[k]
            require(value.dtype==param.dtype and value.shape==param.shape and bool(torch.isfinite(value).all()),'moment shape/value')
        require(not bool((slot['exp_avg_sq']<0).any()),'negative second moment')
    require(np.isfinite(st['history']['total']),'nonfinite total')
def apply_original(obj,st):
    if isinstance(obj,ReturnFit):obj.rng2.bit_generator.state=st['queue']['rng2']
    normal(obj,st)
def restore(obj,st):
    validate(obj,st)
    before=globals_rng()
    try:
        witness=copy.deepcopy(obj)
        require(not any(a is b for a,b in zip(witness.net.parameters(),obj.net.parameters(),strict=True))and
                witness.rng is not obj.rng and witness.optim is not obj.optim,'shared shadow')
        if hasattr(obj,'rng2'):require(obj.rng2 is not witness.rng2,'second generator')
        apply_original(witness,st)
        require(fingerprint(witness.state())==fingerprint(st),'shadow')
    finally:apply_rng(before)
    apply_original(obj,copy.deepcopy(st))
def source(case):
    if case=='W':
        root=X/'checks/offline'/digest(Path(training.__file__))[:10]
        d=root/'live/128'
        t=read(d/'contract.json');require(t['budget']==128 and t['registration']==digest(root/'registration.json'),'W')
        m,st,_,_=obtain(d,t)
        require(read(root/'verified.json')['interruption']==128,'proof')
        return st,receipt(m),Batch(history_bank('native')),Fitting,normal
    root=X/'preparations/return-mc'
    require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'MC')
    a,b=[fetch(root,s,'return-mc-512','updates',512)for s in 'AB']
    require(receipt(a[0])==receipt(b[0])and a[2]==b[2],'MC pair')
    return a[1],receipt(a[0]),Returns('return-mc','A'),ReturnFit,monte
def wrong(st,case):
    s=copy.deepcopy(st)
    state=s['adam']['state'];key=next(k for k,v in state.items()if v['exp_avg'].ndim>1)
    if case=='moment':state[key]['exp_avg']=state[key]['exp_avg'].reshape(-1)
    elif case=='variance':state[key]['exp_avg_sq'].view(-1)[0]=-1.
    elif case=='clock':state[key]['step']+=1
    elif case=='missing':del state[key]
    elif case=='history':del s['history']['nonzero']
    elif case=='net':s['net'][list(s['net'])[-1]]=torch.empty(33)
    elif case=='pcg':s['queue']['pcg']['bit_generator']='MT19937'
    elif case=='position':s['queue']['i']+=1
    elif case=='rng2':del s['queue']['rng2']
    else:raise KeyError(case)
    return s
def experiment(key,expected,receipt_,data,cls,previous):
    errors={}
    for problem in ['net','moment','variance','clock','missing','history','pcg','position']+(['rng2']if key=='MC'else[]):
        results={}
        for label,installer in [('prior',previous),('guarded',restore)]:
            obj=cls(None)
            before=obj.state();source_=wrong(expected,problem)
            error=''
            try:
                verify_off(source_)
                installer(obj,source_)
            except (KeyError,ValueError,TypeError,RuntimeError)as exc:error=type(exc).__name__+' '+str(exc)[:112]
            after=obj.state()
            changed=[k for k in sorted(before)if fingerprint(before[k])!=fingerprint(after[k])]
            results[label]=dict(rejection=error,changed=changed)
            if label=='guarded':require(error and not changed,'live mutation '+problem)
            if label=='prior'and problem=='moment'and not error:
                try:obj.step_once(data)
                except (ValueError,RuntimeError)as exc:results[label]['first_update_error']=str(exc)[:146]
                else:raise ValueError('incompatible moment did not fail')
        errors[problem]=results
    good={};alias={}
    for label,method in [('prior',previous),('guarded',restore)]:
        obj=cls(None);provided=copy.deepcopy(expected)
        method(obj,provided)
        init=fingerprint(obj.state());require(init==fingerprint(expected),'accepted transfer')
        source_steps=[slot['step']for slot in provided['adam']['state'].values()]
        live_steps=[v['step']for v in obj.optim.state.values()]
        shared=sum(a.data_ptr()==b.data_ptr() for a,b in zip(source_steps,live_steps,strict=True))
        record=obj.step_once(data)
        good[label]=dict(before=init,next=record,after=fingerprint(obj.state()))
        changed=[k for k in sorted(provided)if fingerprint(provided[k])!=fingerprint(expected[k])]
        alias[label]=dict(addresses=shared,total=len(source_steps),changed=changed,steps=sorted(set(int(v)for v in source_steps)))
        if label=='guarded':require(not changed and not shared,'source mutated')
        else:require(changed==['adam']and shared,'unconfirmed shared clock')
    require(good['prior']==good['guarded'] and good['prior']['before']!=good['prior']['after'],'first update changed')
    if key=='W':
        root=X/'checks/offline'/digest(Path(training.__file__))[:10]/'live/512'
        tape=obtain(root,read(root/'contract.json'))[2]
        require(json.loads(tape.splitlines()[0])==good['prior']['next'],'historical W129')
    return dict(signed=receipt_,adversarial=errors,valid=good['guarded'],alias=alias)
def control():
    setup();spec={k:source(k)for k in ('W','MC')}
    reg=pin(TEST,dict(device=profile(torch),policy='only copies; original snapshots and recipients with fabricated incompatible states never published',
                    inputs={k:v[1] for k,v in spec.items()}),[SOURCE,Path(training.__file__),Path(returns.__file__),X/'bridge112.py',X/'engine112.py'])
    rows={}
    for k,data in spec.items():
        rows[k]=experiment(k,*data)
        old=[v['prior']for v in rows[k]['adversarial'].values()]
        print(k,len(old),'partial',sum(bool(v['changed']and v['rejection']) for v in old),'accepted',sum(not v['rejection']for v in old),
              'next',rows[k]['valid']['next']['step'],flush=True)
    save(TEST/'verified.json',dict(registration=reg,proof=rows))
    print(name(TEST))
if __name__=='__main__':control()
