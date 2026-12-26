"""M-44. Verify the signed H-04 comparisons without re-entering any evaluation or training.
There is deliberately no fallback to re-execution for an incomplete receipt.
"""
from scope112 import *
import cutlist112
import contextlib, collections, copy
from unittest.mock import patch
import once112 as safe,replayrisk112 as old,workmatched112 as work
import servicepath112 as sp
m=work.m
j=work.j
ENTRY=Path(__file__)
BASE=X/'checks/contrast-reopen'/digest(ENTRY)[:10]
SCOPES=('joint','fixed')
def verified_score(owner,record,actual,score,rows):
    require(owner['registration']==record['registration'] and owner['key']==record['key'] and
        owner['parent']==record['parent'] and owner['location']==record['location'],'wrong generation')
    require(record['receipt']==actual and record['score']==score and actual['weights']==score['weights'],'mixed model')
    require(score==safe.metrics(rows,actual['weights']),'invalid ledger')
    return dict(identity=owner,state=actual,bound=sha(pack(record)),result=score)
def unit():
    if (BASE/'copies.json').exists():
        require(read(BASE/'copies.json')['code']==digest(ENTRY),'old tests')
        print('already checked');return
    endpoints=[j.origin112.action_dev,j.sameparent112.action_dev]
    require(all(v is old.early.action_dev is safe.EVAL for v in endpoints),'different functions')
    owner=dict(registration='local',key='M1',parent='E50',location='copy')
    weight=dict(weights=old.Net.code,key='one')
    with old.toy()as calls:
        results=[]
        for i,fn in enumerate(endpoints):
            out=BASE/('toy'+str(i))
            first=fn(old.Net(),out);before=calls.copy();second=fn(old.Net(),out)
            require(first==second and calls['commands']-before['commands']==100,'missing repetition')
            rows=read(out/'dev.json');record=dict(owner,receipt=weight,score=first)
            before=calls.copy();receipt=verified_score(owner,record,weight,first,rows)
            require(receipt==verified_score(owner,record,weight,second,rows)and calls==before,'read-only')
            wrong=copy.deepcopy(rows);wrong[3]['commands']='7'
            checks=[(dict(owner,**{k:'elsewhere'}),record,weight,first,rows)for k in owner]
            checks.extend([(owner,record,dict(weight,key='two'),first,rows),(owner,record,dict(weight,weights='other'),first,rows),
                (owner,record,weight,dict(first,wins=7),rows),(owner,record,weight,first,wrong),(owner,record,weight,first,rows[:-1]),
                (owner,dict(record,score=dict(first,tape='other')),weight,first,rows)])
            bad=[]
            for n,trial in enumerate(checks):
                try:verified_score(*trial)
                except ValueError as exc:bad.append([n,str(exc)])
                else:raise ValueError('mutation accepted '+str(n))
            require(calls==before and len(bad)==10,'side effect')
            results.append(dict(endpoint=fn.__module__,commands=200,reread=0,rejected=bad))
    print(name(BASE),save(BASE/'copies.json',dict(code=digest(ENTRY),evaluator=digest(Path(old.early.__file__)),
       sites=[digest(Path(z.__file__)) for z in [j.origin112,j.sameparent112]],tests=results,
       limit='Synthetic calls only. Published historical records cannot prove exactly-once execution.')))
def deny(*a,**kw):
    raise ValueError('new evaluation or optimization is not permitted')
@contextlib.contextmanager
def no_training():
    with contextlib.ExitStack()as stack:
        for host,field in [(j.origin112,'action_dev'),(j.sameparent112,'action_dev'),(old.early,'action_dev'),
            (j.torch.optim.Adam,'step'),(old.early.course,'CourseRide'),(j,'prepared_online'),(j.act,'live_panel')]:
            stack.enter_context(patch.object(host,field,deny))
        yield
def score_case(scope,k,prior,expected,partial):
    joint=scope=='joint'
    d=m.OLD/k if joint else j.RECHECK/k
    root=m.OLD if joint else d
    target=d if joint else d/'fixed'
    arm='hist'if k!='T46'else 'joint'if joint else 'control'
    check=d/'verified.json';cfg=root/'registration.json';proof=read(check)
    reg=digest(cfg)
    if joint:
        require(proof['parent']==prior and expected==proof,'different upstream')
        meta=proof['proof']
        label=k
    else:
        obj=read(cfg)['spec']
        require(obj['ancestor']['key']==prior and proof['key']==obj['key']==k and obj['target']==expected and
            digest(d/'pair.json')==proof['paired'],'single input')
        meta=proof['fixed'];label=obj['key']
    stem=d/arm;recipe=j.schedule()[k]
    parent=prior;generations=[]
    for cut in recipe['thresholds']:
        where=stem/(k+'-'+str(cut))
        contract=read(where/'contract.json')
        if not generations:recorded_parent=contract['parent']
        require(contract['parent']==parent and contract['registration']==reg and contract['branch']==where.name and
                contract['seed']==recipe['seed'] and contract['budget']==cut,'wrong parent/seed '+scope+' '+k)
        out=j.obtain(where,contract)
        node=out[0]
        require(node['identity']==contract and j.initial_weights(out[1]['net'])==node['weights'],'weights')
        parent=node['semantic'];generations.append([cut,digest(where/'contract.json'),j.receipt(node)])
    tape=read(target/'dev.json');score=read(target/'score.json')
    require(digest(target/'dev.json')==score['tape'] and meta['end']==node['end'],'scores or counters')
    owner=dict(registration=reg,key=k,parent=prior,location=name(target))
    state=dict(registration=proof['registration'],key=label,parent=recorded_parent,
               location=name(target),receipt=meta['receipt'],score=meta['dev'])
    result=verified_score(owner,state,j.receipt(node),score,tape)
    physics=work.confirm_dev(tape)
    require(physics['steps']==score['steps'] and physics.get('success',0)==score['wins'],'physical result')
    z=collections.Counter()
    for x in tape:
        v,_=sp.inspect(x,work.arena()[x['name']]);z[v['skill']+'/'+v['category']]+=1
    relative=j.online112.compare(tape,m.live_dev(k))
    if not partial:
        expected_pair=read(d/'delta.json') if joint else read(d/'pair.json')['fixed_to_own']
        require(relative==expected_pair,'direction of difference')
    return dict(closure=result,source=digest(check),generations=generations,physics=physics,labels=dict(z),
        common=relative['common'],own_gain=len(relative['gained']),own_loss=len(relative['lost']),same=relative['identical'])
def dependencies(path):
    spec=read(path)
    for f,h in spec['source'].items():require(digest(D/f)==h,'changed file '+f)
    return spec['spec']
def check(scope,until=None):
    require(scope in SCOPES and read(BASE/'copies.json')['code']==digest(ENTRY),'offline controls')
    stages=list(j.NET_ORDER[1:]if scope=='joint'else j.REPLACED)
    parent=j.receipt(m.primary('R39')[0]);seen={'R39':parent['key']}
    index={};known={}
    if scope=='joint':
        plan=dependencies(m.OLD/'registration.json')
        require(plan['r39']==parent,'initial state')
        if not until:
            full=read(m.OLD/'verified.json')
            require(full['registration']==digest(m.OLD/'registration.json')and
                    read(m.OLD/'comparison.json')['source']==digest(m.OLD/'verified.json')and set(full['stages'])==set(stages),'joint report')
    for k in stages:
        if scope=='joint':
            prior=seen[j.PREV[k]]
            expected=read(m.OLD/k/'verified.json') if until else full['stages'][k]
        else:
            dependencies(j.RECHECK/k/'registration.json')
            prior=m.primary(j.PREV[k])[0]['semantic'];expected=j.receipt(m.primary(k)[0])
        record=score_case(scope,k,prior,expected,bool(until))
        seen[k]=record['closure']['state']['key']
        index[k]=record;known[k]=record['closure']['result']['wins']
        if until==k:break
    if until:
        require(k==until,'bad partial point');print('prefix',scope,known);return
    require(len(index)==(20 if scope=='joint'else 9),'point count')
    doc=dict(code=digest(ENTRY),tests=digest(BASE/'copies.json'),actors=index,proofs=sum(len(v['generations'])for v in index.values()))
    print(name(BASE),scope,save(BASE/(scope+'.json'),doc),known,flush=True)
def join():
    d=collections.defaultdict(list);points={}
    for s in SCOPES:
        f=BASE/(s+'.json')
        t=read(f);require(t['code']==digest(ENTRY)and t['tests']==digest(BASE/'copies.json'),'different controls')
        for k,r in t['actors'].items():
            v=r['closure']['result']
            d[v['weights']].append((s,k,v['tape']))
        points[s]=dict(source=digest(f),stages=len(t['actors']),generations=t['proofs'])
    same={k:v for k,v in d.items()if len(v)>1}
    require(all(len({z[2] for z in v})==1 for v in same.values()),'divergent dev tapes for identical policy')
    print(name(BASE),save(BASE/'verified.json',dict(states=points,unique_weights=len(d),shared=same)))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='synthetic':unit()
    else:
        j.cpu_only()
        with no_training():
            if mode=='complete':
                for s in SCOPES:check(s)
                join()
            else:check(mode,sys.argv[2]if len(sys.argv)>2 else None)
