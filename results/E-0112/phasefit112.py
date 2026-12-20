"""Store the fitted gain, bias or delta inside the authenticated history. Do not add a seventh storage component."""
from teach112 import *
import shape112,teach112
EXTRA=[Path(__file__)]
def canonical_state(st):
    require(set(st)==STATE|{'learned'},'incomplete fitted state')
    return {**{k:v for k,v in st.items() if k in STATE},'history':dict(training=st['history'],parameters=st['learned'])}
def fitted_state(res):
    if not res:return res
    m,st,tape,info=res
    require(set(st['history'])=={'training','parameters'},'incomplete coordinates')
    result={**st,'history':st['history']['training'],'learned':st['history']['parameters']}
    require(fingerprint(canonical_state(result))==fingerprint(st),'coordinate round-trip')
    return m,result,tape,info
def commit_fit(d,spec,st,tape,data):
    return fitted_state(commit(d,spec,canonical_state(st),tape,data))
def read_fit(*args,**kwargs):return fitted_state(obtain(*args,**kwargs))
@contextlib.contextmanager
def context_fit():
    with contextlib.ExitStack() as stack:
        for lib,attribute in [(shape112,'SHAPECODE'),(teach112,'UCODE')]:
            stack.enter_context(patch.object(lib,attribute,getattr(lib,attribute)+EXTRA))
            stack.enter_context(patch.object(lib,'commit',commit_fit))
            stack.enter_context(patch.object(lib,'obtain',read_fit))
        yield
def local_check():
    cpu_only();root=X/'checks/fitted-state'/digest(Path(__file__))[:10]
    spec=dict(scope='universal storage local fixture',components=sorted(STATE),reason='private learned coordinates must survive a resume')
    reg=pin(root,spec,[*EXTRA,X/'engine112.py',X/'bridge112.py',Path(shape112.__file__),Path(teach112.__file__)])
    proof={}
    for k,n in [('gain',15),('theta',56),('delta',128*83)]:
        st=dict(net={'p':torch.zeros(3)},adam={'state':{}},history={'metric_prefix':'test'},rng={},queue=dict(i=0),
             counters=dict(updates=0),learned={k:torch.arange(n,dtype=torch.float32)})
        contract=dict(registration=reg,branch=k,unit='transform',budget=0,codec='zlib',parent='fixture')
        try:storage.check_tape(b'transform',dict(contract,end=st['counters']),st)
        except ValueError as exc:require(str(exc)=='components','wrong error')
        else:raise ValueError('extra key unexpectedly accepted')
        out=read_fit(root/k,contract,False)
        if not out:out=commit_fit(root/k,contract,st,b'transform',dict(scope='fixture'))
        m,loaded,_,_=read_fit(root/k,contract)
        require(fingerprint(loaded)==fingerprint(st) and fingerprint(loaded['learned'])==fingerprint(st['learned']),'fixture')
        proof[k]=dict(elements=n,legacy_rejected=True,weights=m['weights'],history=m['parts']['history'],restored=True)
    save(root/'verified.json',dict(registration=reg,proof=proof));print(name(root),proof)
def main(k,mode):
    if k=='check':local_check();return
    require(k in ('A47','S47','W48','N49','U46'),'fitted actor')
    with context_fit():
        if mode in ('control','cut'):
            if k=='U46':return teach112.control_teacher(64 if mode=='cut' else None)
            return shape112.ref_shape(k)
        if mode=='run':
            if k=='U46':teach112.sign_teacher()
            else:shape112.shape_register(k)
            run_pair(Path(__file__),WAY/k,[k]);compare_late(k)
        elif k=='U46':teach112.own_teacher(mode)
        else:shape112.new_shape(k,mode)
if __name__=='__main__':
    for k in sys.argv[1].split(','):main(k,sys.argv[2])
