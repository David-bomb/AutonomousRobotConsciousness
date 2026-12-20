"""M-59. Bind the exact original UTC/targets and read completed evidence without republication.
The registered progressive / optimizer / dev programs remain unmodified.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import guidedorders112 as old
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/start-binding'/digest(ENTRY)[:10]
REG='fa76086ee8d11bb88175e042929603f6877a5aed1593081c0327592d1dfd04ce'
DRIVER='08101dbad2e288364ffb8cbf1f286cddd84a5a96017df9f861912948d3682408'
g=old.g;ic=old.ic;ct=ic.ct
def plan():
    return dict(authority=REG,entry=digest(ENTRY),kernel=DRIVER,modes=old.PLANS,
                binding='exclusive launch before old invocation; verify original time and all previous proofs read-only')
def signed():
    require(digest(old.ENTRY)==DRIVER and digest(old.BASE/'registration.json')==REG,'signed controller')
    return old.verified()
def required(path):
    require(g.owner.present(path),'missing evidence '+name(path))
    return digest(path)
def file_set(records):
    return {name(p):required(p) for p in records}
def exclusive(path,data):
    g.owner.normalized(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    b=pack(data)
    with path.open('xb')as f:
        require(f.write(b)==len(b),'short record')
        f.flush();os.fsync(f.fileno())
    require(required(path)==sha(b),'initial receipt')
    return sha(b)
def request(ctx,stamp):
    return dict(guard=ctx['guard'],targets=sorted(ctx['targets']),time=stamp)
def verify_start(context,info,path):
    record=request(context,info['time']);payload=pack(record)
    require(info['authority']==REG and info['plan']==sha(pack(plan()))and info['key']==context['key']and
            info['expected']==sha(payload) and required(path)==sha(payload)and path.read_bytes()==payload,'different launch')
def opening(context,stamp):
    return dict(key=context['key'],time=stamp,expected=sha(pack(request(context,stamp))),authority=REG,plan=sha(pack(plan())))
def check_seal(frozen,paths):
    require(frozen==file_set(paths),'snapshot changed')
def starts(i):
    return old.BASE/('started-'+i+'.json'),BASE/(i+'-opening.json')
def main_teacher():
    p=X/'checks/late-totals/2414dfb569/9.json'
    require(required(p)=='ed65fe251ec4788b2b6e001caada776970818fbbd79bca126ac7f2d09d81cc6f','teacher ledger')
    return read(p)['stages']['U46']['points'][-1]['receipt']['key']
def compare(i,spec):
    ctx=old.context(i,spec)
    folder=old.core.get(int(i))
    launch,op=starts(i)
    declaration=ct.BASE/(i+'.json');witness=ic.BASE/(i+'.json')
    arm=old.BASE/(i+'.json');reg=folder/'registration.json';proof=folder/'verified.json'
    east=folder/'E50/hist/E50-0/contract.json'
    files=[op,launch,arm,declaration,witness,reg,proof,east]
    for stage in old.PLANS[i]:
        dest=folder/stage;token=dest/g.owner.LATE
        files.extend(dest/n for n in ('freeze.json','freeze-proof.json','budgets.json','verified.json','pairs.json',
              'evaluation.bin','evaluation-proof.json','dev.json','score.json','public.npz','links.json'))
        files.extend([token,g.booking(token),g.owner.witness(token)])
    snapshot=file_set(files)
    start=read(op);verify_start(ctx,start,launch)
    report=read(arm)
    require(report==dict(launch=start['expected'],restores=[],teacher=[],masks=[],
        proof=dict(outcome=required(proof),registration=REG,claims=required(witness),count=len(ctx['targets']))),'wrong arm certificate')
    body=read(proof);setup=read(reg)
    require(body['registration']==required(reg) and body['source']==spec['plans'][i]['anchor']and
            setup['spec']['master']==spec['master']and setup['spec']['plan']==spec['plans'][i]['plan']and
            set(body['rows'])==set(old.PLANS[i]),'contract changed')
    anchor=spec['plans'][i]['plan']['anchor']
    identity=old.core.BASE/'anchors'/(anchor+'.json')
    require(required(identity)==body['source'],'wrong starting point')
    donor=read(identity)['point']
    require(setup['source']==file_set([old.core.ENTRY,old.core.BASE/'registration.json',identity])and
            setup['spec']==dict(donor=donor,master=spec['master'],plan=spec['plans'][i]['plan']),'unknown registration source')
    c,loaded=old.inspect(i,spec)
    require(c==ctx and set(loaded)==ctx['targets'],'missing assignment')
    entries=list(g.archived(ctx));seen,logs=g.reports(ctx,entries)
    require(len(entries)==1 and seen==loaded,'incomplete, duplicated or recovered report')
    assigned={f:g.booking(D/f)for f in seen}
    ic.verify_external(ctx,assigned)
    key,targets=ct.expected(i)
    require(key==ctx['key']and targets==set(loaded),'different roster')
    released={f:ct.publication(f,h)for f,h in loaded.items()}
    require(read(declaration)==dict(name=i,sources=logs,registration=ctx['authority'],script=digest(ct.ENTRY),
               count=len(released),claims=released),'wrong publication ledger')
    group=dict(commands=logs,reported=seen,restored={},claims=seen,guard=REG,external={f:[name(p),required(p)]for f,p in assigned.items()})
    require(read(witness)==dict(groups={key:group},verifier=digest(ct.ENTRY),declaration=required(declaration),supplemental=False,
        location=name(ct.BASE),count=len(seen),source=digest(ic.ENTRY),kernel=digest(g.ENTRY)),'wrong ownership ledger')
    lineage={anchor:donor}
    for stage in old.PLANS[i]:
        h=body['rows'][stage]
        d=folder/stage;v=read(d/'verified.json');freeze=read(d/'freeze.json');score=read(d/'score.json')
        require(freeze['tag']==stage and freeze['weights']==freeze['signature']['weights']==score['weights']
              and freeze['parent']==lineage[old.core.j.PREV[stage]],'parent or identity '+stage)
        lineage[stage]=freeze['signature']
        require(required(d/'public.npz')==score['frames']['inputs']and required(d/'links.json')==score['frames']['indexes'],'observations')
        require(required(d/'verified.json')==h and v['receipt']['dev']==score and required(d/'freeze.json')==v['freeze']
              and v['receipt']['receipt']==freeze['signature']and v['receipt']['end']==freeze['end']and
              freeze['registration']==required(reg)and v['comparison']==required(d/'pairs.json')and
              v['budget']==required(d/'budgets.json')==freeze['budgets'],'bad stage '+stage)
    m=read(east)
    origin=lineage['U46']['key'] if i=='6' else main_teacher()
    require(m['parent']==lineage['RN49']['key']and m['teacher']==origin and m['budget']==0 and
            m['registration']==required(reg)and m['stage']=='E50'and m['branch']=='E50-0','changed east parent or teacher')
    check_seal(snapshot,files)
    require(logs==file_set([p for p,_ in entries]) and entries==list(g.archived(ctx)),'report changed')
    return dict(files=snapshot,plan=sha(pack(plan())),key=key,actor_count=len(seen),launch=start['expected'])
def verify(i,spec):
    f=BASE/(i+'-result.json')
    require(required(f)==sha(pack(compare(i,spec))),'result binding')
    print('read-only',i,digest(f),flush=True)
def register():
    spec=signed()
    require(not BASE.exists(),'already bound')
    for i in old.PLANS:
        ctx,state=old.inspect(i,spec)
        require(not state and not old.core.get(int(i)).exists()and not starts(i)[0].exists()and not list(g.archived(ctx)),'partial run')
    print(name(BASE),exclusive(BASE/'registration.json',plan()),flush=True)
def run(i):
    spec=signed()
    require(required(BASE/'registration.json')==sha(pack(plan())),'wrong launch plan')
    for n in old.PLANS:
        if int(n)<int(i):verify(n,spec)
    launch,op=starts(i)
    require(not launch.exists()and not op.exists()and not (BASE/(i+'-result.json')).exists(),'prior attempt')
    ctx,known=old.inspect(i,spec)
    require(not known and not old.core.get(int(i)).exists()and not list(g.archived(ctx)),'previous work')
    require(all(not g.owner.present(p)for p in (old.BASE/(i+'.json'),ct.BASE/(i+'.json'),ic.BASE/(i+'.json'))),'previous receipt')
    stamp=utc();info=opening(ctx,stamp);expected=exclusive(op,info)
    original=g.runner.invoke
    calls=[]
    def invoke(which,args):
        require(not calls and [which,*args]==['progressive112','run',i],'unregistered invocation')
        calls.append(i)
        verify_start(ctx,info,launch)
        require(required(op)==expected,'changed external start')
        result=original(which,args)
        verify_start(ctx,info,launch)
        require(required(op)==expected,'changed external start')
        return result
    with patch.object(old,'utc',lambda:stamp),patch.object(g.runner,'invoke',invoke):
        old.run(i)
    require(calls==[i] and required(op)==expected and PRE==pin.verify()and
            signed()==spec and required(BASE/'registration.json')==sha(pack(plan())),'scope drift')
    verify_start(ctx,info,launch)
    record=compare(i,spec)
    print(i,exclusive(BASE/(i+'-result.json'),record),flush=True)
    verify(i,spec)
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['register']:register()
    elif len(args)==2 and args[1]in old.PLANS and args[0]in ('run','verify'):
        if args[0]=='run':run(args[1])
        else:
            require(required(BASE/'registration.json')==sha(pack(plan())),'wrong command')
            verify(args[1],signed())
    else:raise ValueError('unsupported option')
