"""Scoped dispatch for subsequent full-state transfers with detached Adam and offline preflight.
No changes to the immutable early entry points, committed states or running workers.
"""
from pathlib import Path
import copy,contextlib,sys,runpy,types
from unittest.mock import patch
import protectfit112 as offline_guard,ownership112 as online_guard
import stream112,bridge112
from scope112 import X,require,read,digest,save,name
torch=offline_guard.torch
SELF=Path(__file__)
TEST=X/'checks/detached-control'/digest(SELF)[:10]
PROGRAMS={'cross','shortgoals','thin','providers','onward','phasefit','launch','apprentice','way','end','transfer','drive_outlets','freeze'}
PUBLISH=bridge112.paired_register
PAIR=bridge112.run_pair
ORIGINAL=stream112.apply
ADAM=torch.optim.Adam.load_state_dict
def independent(optimizer,state):
    return ADAM(optimizer,copy.deepcopy(state))
def valid_install(l,state,*args,**kwargs):
    if 'adam' in state:online_guard.moment_dimensions(l,state)
    return ORIGINAL(l,copy.deepcopy(state),*args,**kwargs)
def proof(mod):
    a=mod/'verified.json';require(read(a)['registration']==digest(mod/'registration.json'),'proof '+name(mod))
    return a
def inputs():
    return [SELF,offline_guard.SOURCE,online_guard.HERE,proof(offline_guard.TEST),proof(online_guard.WORK)]
def signature(root,plan,files):
    return PUBLISH(root,plan,[*files,*inputs(),proof(TEST)])
def children(script,root,args):
    f=Path(script).resolve();key=f.stem.removesuffix('112')
    require(key in PROGRAMS and f==X/(key+'112.py'),'entrypoint '+str(f))
    require(read(root/'registration.json')['source'][name(SELF)]==digest(SELF),'unbound entry')
    return PAIR(SELF,root,[key,*args])
@contextlib.contextmanager
def install():
    with contextlib.ExitStack()as stack:
        stack.enter_context(patch.object(offline_guard.Fitting,'restore',offline_guard.restore))
        stack.enter_context(patch.object(offline_guard.ReturnFit,'restore',offline_guard.restore))
        stack.enter_context(patch.object(stream112,'apply',valid_install))
        stack.enter_context(patch.object(torch.optim.Adam,'load_state_dict',independent))
        for m in list(sys.modules.values()):
            if not isinstance(m,types.ModuleType):continue
            f=vars(m).get('__file__')
            if not f or Path(f).parent!=X or m is sys.modules[__name__]:continue
            for field,standard,hook in [('paired_register',PUBLISH,signature),('run_pair',PAIR,children)]:
                if vars(m).get(field)is standard:stack.enter_context(patch.object(m,field,hook))
        require(bridge112.paired_register is signature and bridge112.run_pair is children,'dispatch')
        yield
def control():
    p=offline_guard;p.setup()
    source=inputs();details={}
    reg=p.pin(TEST,dict(device=p.profile(torch),test='valid W/MC restore, rejection before live mutation, separate clocks online, signed worker binding'),source)
    with install():
        for key in ('W','MC'):
            st,record,data,cls,_=p.source(key)
            expect=read(p.TEST/'verified.json')['proof'][key]['valid']
            obj=cls(None)
            initial=p.fingerprint(obj.state());failed=0
            for case in ('moment','missing','clock','variance','net','history','pcg','position')+ (('rng2',) if key=='MC' else ()):
                try:obj.restore(p.wrong(st,case))
                except (ValueError,TypeError,KeyError,RuntimeError):failed+=1
                else:raise ValueError('bad transfer accepted')
                require(p.fingerprint(obj.state())==initial,'mutated')
            h=p.fingerprint(st)
            obj.restore(st)
            require(p.fingerprint(obj.state())==h==expect['before'],'valid')
            require(obj.step_once(data)==expect['next'] and p.fingerprint(obj.state())==expect['after']and p.fingerprint(st)==h,'next step')
            details[key]=dict(negative=failed,next=expect['after'],source=h)
        o=online_guard
        cfg=read(o.HEAD/'registration.json')['spec']['programs'][o.D25][0]
        _,st,*_=o.verified_end(o.HEAD,'A',o.D25,65536)
        lay=o.bundle(o.LAYOUT,'A')[0];q,cards=o.configure(cfg,lay,None);o.choose(q,cfg,None)
        net=o.new_learner(o.early_source('A')[1]['net'],cfg)
        before=p.fingerprint(o.full(net,q,{}))
        for case in ('moment','variance'):
            try:o.stream112.install(net,q,p.wrong(st,case))
            except ValueError:pass
            else:raise ValueError('bad moment accepted')
            require(before==p.fingerprint(o.full(net,q,{})),'online mutation')
        h=p.fingerprint(st);record=o.atomic112.install_safe(net,q,st)
        require(h==p.fingerprint(o.full(net,q,record)),'online')
        steps=[v['step']for v in net.optim.state.values()];given=[v['step']for v in st['adam']['state'].values()]
        require(all(a.data_ptr()!=b.data_ptr() for a,b in zip(steps,given,strict=True)),'clock alias')
        steps[0].add_(1);require(h==p.fingerprint(st),'source changed')
        details['online']=dict(negative=2,detached=len(steps),state=h)
        for key in PROGRAMS:
            code=X/(key+'112.py');require(code.is_file(),key)
    require(torch.optim.Adam.load_state_dict is ADAM and bridge112.run_pair is PAIR,'not scoped')
    save(TEST/'verified.json',dict(registration=reg,test=details))
    print(name(TEST),details)
def execute(k,args):
    require(k in PROGRAMS,'unsupported worker')
    proof(TEST);inputs()
    target=X/(k+'112.py')
    with install():
        old=sys.argv
        try:
            sys.argv=[str(target),*args]
            runpy.run_path(str(target),run_name='__main__')
        finally:sys.argv=old
if __name__=='__main__':
    if sys.argv[1]=='control':control()
    else:execute(sys.argv[1],sys.argv[2:])
