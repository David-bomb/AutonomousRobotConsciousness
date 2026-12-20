"""H-39 and H-40. Exercise fit and U46 state transfer only, never the loss or a policy.
Use isolated objects, the original copy/load/RNG statements, and a tensor check instead of a head forward.
"""
from scope112 import *
import cutlist112
import pinnedpicks112 as pin
PRE=pin.verify()
import linkedtests112 as test,fitguard112 as fg,phasefit112 as phase
import contextlib,copy,ast,types
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/late-fit-transfer'/digest(ENTRY)[:10]
s=test.s;torch=s.torch;teach=fg.teach
PARAMS=F/'service_skillorder48.py'
EXPECTED='9b08e7772412a6a97130ab876c4cb4f8f187cc20aaef7794d9caf5949ffc6426'
ERRORS=(ValueError,TypeError,RuntimeError,KeyError,IndexError)
def change(st,fault):
    if fault=='pcg':st['queue']['pcg']['bit_generator']='MT19937'
    elif fault=='rng':st['rng']['python']=(3,(),None)
    elif fault=='net':st['net']['head.0.weight'][0,0]+=1.
    elif fault=='network-shape':st['net']['head.2.bias']=st['net']['head.2.bias'][:-1]
    elif fault=='moment':next(iter(st['adam']['state'].values()))['exp_avg_sq'].flatten()[0]=-1.
    elif fault=='clock':next(iter(st['adam']['state'].values()))['step'].add_(1)
    elif fault=='delta-shape':st['learned']['delta']=st['learned']['delta'][:1]
    elif fault=='delta-value':st['learned']['delta'][0,0]+=1.
    elif fault=='delta-dtype':st['learned']['delta']=st['learned']['delta'].double()
    else:require(fault in ('valid','foreign'),'unknown case')
def edge(k):
    folder,cfg,r=test.point(k)
    data=fg.READ(folder,cfg)
    require(s.receipt(data[0])==r,'unreleased')
    result={}
    for mode in ('original','protected'):
        group={}
        for fault in ('valid','pcg','rng','network-shape','clock','moment'):
            l=test.fit_receiver(k,cfg,data[1])
            st=copy.deepcopy(data[1]);change(st,fault)
            before=fg.fix.parts(l.state());prior=fg.fix.parts(st)
            emergency=s.globals_rng()
            try:
                fg.fit.verify_off(st)
                if mode=='protected':
                    fg.inspect_fit(l,st,test.ALLOWED[k])
                fg.LOAD(l,copy.deepcopy(st))
            except ERRORS as ex:
                diff=sorted(x for x,h in fg.fix.parts(l.state()).items()if h!=before[x])
                require(fault!='valid' and (mode=='original'or not diff),'bad refusal '+str(ex))
                group[fault]=dict(error=type(ex).__name__,reason=str(ex)[:120],changed=diff)
            else:
                require(fault=='valid' or mode=='original','wrong acceptance')
                require(fg.fix.parts(l.state())==prior,'wrong state')
                group[fault]=dict(accepted=True,state=sha(pack(prior)))
            finally:s.apply_rng(emergency)
            require(fg.fix.parts(st)==prior,'source mutated')
        result[mode]=group
    require(result['original']['valid']==result['protected']['valid']and
            result['original']['pcg']['changed']and result['original']['rng']['changed'],'counterexample')
    return dict(records=result,receipt=r)
def statements():
    path=Path(teach.__file__)
    func,=[n for n in ast.parse(path.read_text('utf-8-sig')).body if getattr(n,'name',None)=='fit_teacher']
    wanted=["ctx.delta.copy_(st['learned']['delta'])","ctx.optim.load_state_dict(st['adam'])","apply_rng(st['rng'])"]
    out=[]
    for src in wanted:
        node,=[n for n in ast.walk(func)if isinstance(n,ast.Call)and ast.unparse(n)==src]
        out.append((node.lineno,compile(ast.Expression(node),str(path),'eval')))
    require([n for n,_ in out]==sorted(n for n,_ in out),'transfer order')
    return [c for _,c in out]
def teacher_points():
    ledger=test.audit.TABLE/'9.json'
    require(digest(ledger)==test.audit.SIGNED['9'],'ledger change')
    origin=test.audit.release('R48','9')[0];w=origin[1]['net'];key=origin[0]['semantic'];metric=[]
    for probe,end in zip(read(ledger)['stages']['U46']['points'],(64,128),strict=True):
        p=D/probe['locus']
        require(p==X/'late/U46/A'/('U46-'+str(end))/'contract.json'and p.resolve()==p and digest(p)==probe['sha'],'input')
        cfg=read(p)
        require(cfg['registration']==digest(X/'late/U46/registration.json')and cfg['parent']==key and
            cfg['initial']==origin[0]['weights']and cfg['budget']==end and cfg['start_step']==len(metric),'U46 parent')
        rec=fg.READ(p.parent,cfg)
        require(s.receipt(rec[0])==probe['receipt'],'U46 receipt')
        history=phase.fitted_state(rec)[1]['history']
        require(history==dict(metric_prefix=sha(pack(metric)),prior_steps=cfg['start_step']),'earlier training')
        rows=[json.loads(line)for line in rec[2].splitlines()]
        require([v['step']for v in rows]==list(range(cfg['start_step']+1,end+1)),'range')
        metric.extend((v['loss'],v['norm'])for v in rows)
        key=rec[0]['semantic']
        yield w,p.parent,cfg,rec
def new_teacher(weights,cfg):
    # Recreate constructor RNG and parameter shape, omitting all inferences on training arrays.
    s.setup(cfg['seed'])
    teach.shape_model(None,weights)
    delta=torch.zeros((128,83),device='cuda',dtype=weights['head.0.weight'].dtype,requires_grad=True)
    optimizer=torch.optim.Adam([delta],lr=cfg['inputs']['cfg']['lr'])
    return types.SimpleNamespace(delta=delta,optim=optimizer,data={'examples':cfg['inputs']['usage']['examples']})
def teacher_state(ctx):
    return dict(delta=s.fingerprint(ctx.delta.detach()),optimizer=s.fingerprint(ctx.optim.state_dict()),rng=s.fingerprint(s.globals_rng()))
def transfer(ctx,w,st,ops):
    scope=dict(__builtins__={},ctx=ctx,st=st,apply_rng=s.apply_rng)
    with torch.no_grad():eval(ops[0],scope)
    eval(ops[1],scope)
    # Check the added weights, not the original equivalence of logits on the training panel.
    target={**w,'head.0.weight':w['head.0.weight'].detach().cpu().clone()}
    target['head.0.weight'][:,544:627]+=ctx.delta.detach().cpu()
    require(s.fingerprint(target)==s.fingerprint(st['net'])and s.fingerprint(ctx.optim.state_dict())==s.fingerprint(st['adam']),'restore U46')
    eval(ops[2],scope)
    require(s.fingerprint(s.globals_rng())==s.fingerprint(st['rng']),'RNG roundtrip')
def teacher():
    ops=statements();records=list(teacher_points())
    weights,folder,cfg,rec=records[0]
    fg.authenticated(rec,cfg)
    original=phase.fitted_state(rec)[1]
    result={}
    for mode in ('original','protected'):
        part={}
        for f in ('valid','delta-shape','delta-dtype','delta-value','net','moment','clock','rng','foreign'):
            st=copy.deepcopy(original);change(st,f)
            ctx=new_teacher(weights,cfg)
            if f=='foreign':ctx.optim.param_groups[0]['params'][0]=ctx.delta.detach().clone().requires_grad_()
            before=teacher_state(ctx);prior=fg.fix.parts(st);saved=s.globals_rng()
            try:
                fg.fit.verify_off(st)
                require(st['queue']['size']==ctx.data['examples']and st['history']==dict(metric_prefix=sha(pack([])),prior_steps=0),'cursor')
                if mode=='protected':fg.inspect_teacher(ctx,weights,st,cfg)
                transfer(ctx,weights,st,ops)
            except ERRORS as ex:
                diff=sorted(k for k,h in teacher_state(ctx).items()if h!=before[k])
                require(f!='valid'and (mode=='original'or not diff),'late refusal '+str(ex))
                part[f]=dict(error=type(ex).__name__,reason=str(ex)[:120],changed=diff)
            else:
                require(f=='valid'or mode=='original','unexpected teacher success')
                part[f]=dict(accepted=True,state=teacher_state(ctx))
            finally:s.apply_rng(saved)
            require(fg.fix.parts(st)==prior,'source changed')
        result[mode]=part
    require(result['original']['valid']==result['protected']['valid']and result['original']['rng']['changed'],'teacher example')
    ctx=new_teacher(weights,cfg)
    def light(*_):return ctx
    events=[];chain=[]
    with patch.object(fg,'BUILDER',light),patch.object(teach,'teach_context',light),fg.install({},events),phase.context_fit():
        require(teach.obtain is phase.read_fit and teach.teach_context(weights) is ctx,'actual callbacks')
        for w,folder,c,raw in records:
            before=teacher_state(ctx)
            out=teach.obtain(folder,c,False)
            require(before==teacher_state(ctx) and s.receipt(out[0])==s.receipt(raw[0]),'changed on load')
            prior=fg.fix.parts(out[1])
            transfer(ctx,w,out[1],ops)
            require(fg.fix.parts(out[1])==prior and fg.fix.parts(phase.canonical_state(out[1]))==out[0]['parts'],'independent source')
            chain.append(dict(key=events[-1],steps=c['budget'],parent=c['parent'],before=before,after=teacher_state(ctx)))
    require(events==[r[3][0]['semantic']for r in records],'teacher coverage')
    return dict(records=result,chain=chain)
def run():
    require(not BASE.exists()and digest(PARAMS)==EXPECTED,'source')
    paths=[ENTRY,PARAMS,test.ENTRY,fg.ENTRY,Path(fg.params.__file__),pin.ENTRY,*[X/(k+'112.py')for k in test.audit.CODES]]
    files={name(p):digest(p) for p in paths}
    s.setup()
    original=s.globals_rng()
    try:
        table={k:edge(k)for k in test.ALLOWED}
        print(name(BASE),save(BASE/'offline.json',table),flush=True)
        proof=teacher()
    finally:s.apply_rng(original)
    require(all(digest(D/k)==v for k,v in files.items())and pin.verify()==PRE,'changed sources')
    print(name(BASE),save(BASE/'verified.json',dict(teacher=proof,offline=digest(BASE/'offline.json'),code=files,
          signatures=PRE,ledger=test.audit.SIGNED['9'],scope='Authenticated A copies. Malformed states only as local in-memory faults. U46 uses copy, Adam and RNG statements and the arithmetic materialization check only. No forward, policy or loss, no training or inference about old interruptions.')))
if __name__=='__main__':run()
