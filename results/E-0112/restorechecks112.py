"""H-37/M-54. Replay just the load expressions on released E-0112 controls.
No gradients, forward passes, environment or updates. The queue continuation is tested on copies only.
"""
from scope112 import *
import cutlist112
import restorelinks112 as fix,matchedlate112 as m,offline112 as fit,phasefit112
from unittest.mock import patch
import ast,copy,contextlib,types
s=fix.learn;torch=s.torch
ENTRY=Path(__file__);BASE=X/'checks/late-restore'/digest(ENTRY)[:10]
TABLE=X/'checks/late-totals/2414dfb569'
SIGNED={'9':'ed65fe251ec4788b2b6e001caada776970818fbbd79bca126ac7f2d09d81cc6f',
        '0':'f07021a584d553ec080656a83206351bf1c97bba426e812097a62304db9e45b3'}
CODES=['scope','cutlist','atomic','safeexec','engine','bridge','stream','online','matchedlate','llequal','teach','offline','turnfit','latebase','ownership','protectfit','restorelinks','phasefit','materials','transfer','early']
def release(k,label):
    ledger=TABLE/(label+'.json')
    require(digest(ledger)==SIGNED[label]and k in ('W44','W45','T46','U46','R40','R48','M1'),'ledger')
    z=read(ledger)['stages'][k]['points'][0]
    p=D/z['locus'];root=p.parent
    require(p.is_relative_to(X/'late'/k/'A' if label=='9' else X/'checks/controlled-groups/27c1509199/joint/R40/matched')
        and p.resolve()==p and digest(p)==z['sha'],'contract')
    cfg=read(p)
    reg=(X/'late'/k if label=='9' else X/'checks/controlled-groups/27c1509199/joint')/'registration.json'
    require(digest(reg)==cfg['registration'],'registration')
    # bridge.obtain runs engine.load: authenticate identity, COMMIT, bodies and tape
    # before selecting one generation, declining ambiguous valid siblings.
    data=s.obtain(root,cfg)
    require(data[0]['identity']==cfg and s.receipt(data[0])==z['receipt'],'generation')
    if k=='U46':data=phasefit112.fitted_state(data)
    return data,cfg
def calls():
    out={}
    for file,func,source in [('stream','block','install(l, q, st)'),('matchedlate','aligned','learn.install(learner, q, res[1])'),
            ('llequal','run','learn.install(model, q, state)'),('teach','fit_teacher',"ctx.optim.load_state_dict(st['adam'])")]:
        p=X/(file+'112.py')
        f,=[t for t in ast.parse(p.read_text('utf-8-sig')).body if getattr(t,'name',None)==func]
        n,=[n for n in ast.walk(f)if isinstance(n,ast.Call)and ast.unparse(n)==source]
        out[file]=compile(ast.Expression(n),str(p),'eval')
    return out
def options(label):
    if label=='protected':return fix.install()
    if label=='previous':return fix.guards.install()
    return contextlib.nullcontext()
def drift(optim,given):
    def fp():return s.fingerprint(given)
    before=fp()
    shared=[]
    for i,rec in optim.state_dict()['state'].items():
        clock=rec['step'];source=given['adam']['state'][i]['step']
        shared.append(clock.device==source.device and clock.data_ptr()==source.data_ptr())
    require(len(shared)>0,'missing moments')
    for slot in optim.state.values():slot['step'].add_(1)
    change=before!=fp()
    require(change==any(shared),'clock attribution')
    return dict(n=len(shared),shared=sum(shared),changed=change)
def offline(k,expr):
    data,cfg=release(k,'9')
    ref=data[1];old=s.fingerprint(ref);stats={}
    for mode in ('original','previous','protected'):
        state=copy.deepcopy(ref);before=s.fingerprint(state)
        rate=state['adam']['param_groups'][0]['lr']
        with options(mode):
            if k=='U46':
                x=torch.nn.Parameter(torch.zeros_like(state['learned']['delta'],device='cuda'))
                ctx=types.SimpleNamespace(optim=torch.optim.Adam([x],lr=rate))
                eval(expr['teach'],{'__builtins__':{},'ctx':ctx,'st':state})
                opt=ctx.optim
                result=s.fingerprint(opt.state_dict())
                require(result==s.fingerprint(state['adam']),'teacher Adam')
            else:
                obj=fit.Fitting(None,seed=cfg['seed'],rate=rate)
                try:obj.restore(state)
                except ValueError as exc:
                    require(mode=='previous'and str(exc)=='moment coverage','unexpected refusal '+str(exc))
                    stats[mode]=dict(refusal=str(exc))
                    continue
                opt=obj.optim;result=s.fingerprint(obj.state())
                require(result==before,'wrong loaded state')
            require(before==s.fingerprint(state),'mutated before clock test')
            stats[mode]=dict(restored=result,**drift(opt,state))
        require(s.fingerprint(ref)==old,'source changed')
    require(stats['original']['restored']==stats['protected']['restored'] and stats['original']['changed']
            and stats['original']['shared']>0 and stats['protected']['n']>0
            and not stats['protected']['shared'] and not stats['protected']['changed'],'counter isolation')
    return dict(receipt=s.receipt(data[0]),slots=sorted(ref['adam']['state']),group=ref['adam']['param_groups'][0]['params'],cases=stats)
def read_layout():
    d=X/'layout';v=read(d/'verified.json')
    require(digest(d/'verified.json')==digest(d/'A/done.json')=='c483e16e0b43c06d19b703f36969558f7123662e493aa93cf9d3325e714752c6'and
        digest(d/'A/data.z')==v['encoded']and digest(d/'registration.json')==v['registration'],'layout input')
    layout,sig=m.j.bundle(d,'A')
    require(sig['raw']==v['raw'],'unpacked training layout')
    return layout
def receiver(t,layout):
    cfg=t['config']
    s.setup(cfg['seed'])
    q,banks=m.base.standard(dict(cfg,course='retry-16-groups'),layout['base'],layout['family'],dict(m.base.ids_by_name(layout['retry'])))
    require(sha(pack(m.base.rows_of(banks)))==t['tasks'],'tasks changed')
    m.base.set_retry(q,cfg,[]);q.decision=cfg['selection_sha']
    l=s.model('grpo',cfg['learning_rate'])
    if 'parameter_mask'in t.get('options',{}):m.base.limit_model(l.net,t['options']['parameter_mask'],t['options'].get('units'))
    return l,q
def branch(expr,kind,arm,layout,stage='R40'):
    report={}
    for mode in ('original','previous','protected'):
        if (kind=='matchedlate'and mode=='previous') or (kind=='llequal'and mode=='original'):continue
        sequence={}
        with options(mode):
            for fault in ('valid','receiver','bad-rng','extra','counter','missing-field','foreign-object'):
                result,cfg=release(stage,arm);st=result[1]
                l,q=receiver(cfg,layout);origin=fix.parts(st)
                if fault=='receiver':q.rng['foreign']=s.random.Random(3)
                elif fault=='bad-rng':st['queue']['rng'][next(iter(q.rng))]=(3,(12,13),None)
                elif fault=='extra':st['queue']['unregistered']=5
                elif fault=='counter':st['counters']['groups']+=1
                elif fault=='missing-field':del st['queue']['weak']
                elif fault=='foreign-object':st=copy.deepcopy(st)
                supplied=fix.parts(st)
                def view():return fix.parts(s.full(l,q,{}))
                before=view()
                values=dict(install=s.install,learn=s,l=l,learner=l,model=l,q=q,st=st,state=st,res=(result[0],st),__builtins__={})
                try:h=eval(expr[kind],values)
                except (KeyError,ValueError,TypeError,RuntimeError,IndexError)as exc:
                    after=view();changes=sorted(k for k in before if before[k]!=after[k])
                    require(fault!='valid' and (mode!='protected'or (not changes and fix.parts(st)==supplied)),'mutation or false rejection '+str(exc))
                    if fault=='receiver' and mode!='protected':require('net'in changes,'observed no receiver change')
                    sequence[fault]=dict(refused=str(exc)[:152],changed=changes)
                else:
                    require(mode!='protected'or fault=='valid','unaccepted guard result')
                    v=fix.parts(s.full(l,q,h))
                    require(v==supplied and fix.parts(st)==supplied,'installed wrong state')
                    test=copy.deepcopy(q);first=test.next()
                    sequence[fault]=dict(accepted=True,state=sha(pack(v)),queue_class=type(test).__qualname__,
                        optimizer=[len(st['adam']['state']),sum(len(g['params'])for g in st['adam']['param_groups'])],
                        mask=cfg.get('options',{}).get('parameter_mask'),
                        next_on_copy=first,after=s.fingerprint(s.qstate(test)),buffers=drift(l.optim,st))
                    if mode=='protected':require(fix.parts(st)==origin and not sequence[fault]['buffers']['shared'],'alias')
        report[mode]=sequence
    valid=[mode['valid']for mode in report.values()]
    require(len({(v['state'],str(v['next_on_copy']),v['after'])for v in valid})==1,'valid path changed')
    return report
def prerefuse():
    data,cfg=release('R40','9')
    st=data[1];bad=copy.deepcopy(st)
    bad['queue']['rng'][next(iter(bad['queue']['rng']))]=(3,(12,13),None)
    l,q=receiver(cfg,read_layout())
    before=fix.parts(s.full(l,q,{}));start=fix.parts(bad)
    try:fix.preflight(l,q,bad)
    except ValueError as exc:
        require(before==fix.parts(s.full(l,q,{}))and start==fix.parts(bad),'preflight change')
        return dict(error=str(exc),receiver=before,source=start)
    raise ValueError('bad shadow RNG accepted')
def run():
    s.setup()
    start={name(p):digest(p) for p in [ENTRY,*[X/(k+'112.py')for k in CODES]]}
    expr=calls()
    layout=read_layout()
    results={k:offline(k,expr)for k in ('W44','W45','T46','U46')}
    save(BASE/'offline.json',dict(records=results,sources=start))
    print(name(BASE),[(k,v['slots'])for k,v in results.items()],flush=True)
    records={k:branch(expr,k,'0' if k=='matchedlate'else'9',layout)for k in ('stream','matchedlate','llequal')}
    records.update({k:branch(expr,'stream','9',layout,k)for k in ('R48','M1')})
    shadow=prerefuse()
    require(all(digest(D/k)==v for k,v in start.items()),'software changed')
    proof=dict(code=start,ledger=SIGNED,records=records,shadow=shadow,offline=digest(BASE/'offline.json'),
        scope='Isolated install expressions on released R40, matched-R40, R48 and M1 states. Next is the native queue on a copy, before any fixed override. No LLDS Common inference. No step, evaluation or claim about historical interruption.')
    print(name(BASE),save(BASE/'verified.json',proof),flush=True)
if __name__=='__main__':run()
