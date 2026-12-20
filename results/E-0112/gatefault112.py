"""H-36. Exercise the original two loops on unique, single-action synthetic inputs only."""
from scope112 import *
import cutlist112,gatefix112 as g,retry112 as retry
from unittest.mock import patch
from types import SimpleNamespace
import ast
s=g.s;r=g.r;torch=g.torch
ENTRY=Path(__file__);BASE=X/'checks/training-pilot-tests'/digest(ENTRY)[:10]
PROBE=F/'retry_candidates.py'
CHECK='ad38a07ab33dcfcfbd9b4f5bcfe27e23a07c1b0821c29b521b21a0dd8957c575'
class Unit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.op=torch.nn.Linear(1,2,bias=False)
        self.register_buffer('offset',torch.zeros(2))
    def forward(self,x):
        return self.op(x)+self.offset

class Single:
    def __init__(self,item):self.item=item;self.command=None
    def view(self):return self.item['name'],self.item['x']
    def step(self,a):
        require(self.command is None and a==int(self.item['x']>0),'wrong action or count')
        self.command=a
        return None,True
    def record(self):
        require(self.command is not None,'not run')
        return dict(name=self.item['name'],commands=str(self.command),success=self.command,status='SUCCESS'if self.command else'FAIL')

def example(native,d2):
    require(len(r.BANDS)==6 and 'd2'in r.BANDS[:5],'six levels')
    selected={};rows={};bank=dict(prefix=[],suffix=[]);parents={}
    def row(title,win):
        return dict(task_id=title,name='synthetic-'+title,x=1. if win else -1.)
    for j in range(120):
        key='c'+str(j%10)
        ids=[]
        for i in range(6):
            name_=f'base{j}-{i}';ids.append(name_)
            rows[name_]=row(name_,j<native if i==5 else (j+i)%2==1)
        selected.setdefault(key,[]).append(dict(parent=j,tasks=ids))
        if j>=110:continue
        point=dict(native=ids[-1])
        for side in bank:
            point[side]=[]
            for i in range(5):
                name_=f'{side}{j}-{i}';point[side].append(name_)
                bank[side].append(row(name_,j<d2 if r.BANDS[i]=='d2'else(i+j)%3==0))
        parents.setdefault(key,[]).append(point)
    return rows,selected,dict(parents=parents,bank=bank)

def once(state,history,native,d2,*,split=False):
    rows,selected,pairs=example(native,d2)
    a=r.mknet(state)
    levels=r.newlevels(a.cuda(),selected,rows)
    b=r.mknet(state)if split else a
    gate,tapes=r.endpoint_gate(b,pairs,rows,levels['tape'])
    require(gate['n']==110 and all(v['d2']==d2 and v['native']==native for v in gate['wins'].values()),'margins')
    chunks=[('cuda',32)]*22+[('cuda',16)]+([('cpu',32)]*17+[('cpu',6)])*2
    require([(d,len(ids))for d,ids in history]==chunks,'batch shape')
    order=[i['name'] for data in (levels['tape'],tapes['prefix'],tapes['suffix'])for i in data]
    require(order==[x[0]for dev,ids in history for x in ids] and len(set(order))==1820,'batch identity')
    return dict(parent=s.early.initial_weights(state),result=gate,levels=levels,tapes=tapes)
def failure(fn,expected,exc=ValueError):
    try:fn()
    except exc as e:
        require(expected.lower() in str(e).lower(),'unexpected refusal '+repr(e))
        return str(e)[:250]
    raise ValueError('accepted '+expected)

def run():
    require(not BASE.exists()and digest(PROBE)==CHECK,'rerun or changed probe')
    require(r.assess_train is retry.assess_train and r.course is retry.course,'parent input')
    s.early.setup()
    history=[]
    def batch(rows,device):
        history.append((device,rows))
        return (torch.tensor([[x[1]]for x in rows],device=device),)
    def nop(v):return v
    def build(state):
        net=Unit()
        net.load_state_dict(state)
        return net.eval()
    state=Unit().state_dict()
    state['op.weight'].copy_(torch.tensor([[-1.],[1.]]))
    before=s.early.initial_weights(state)
    node,=[x for x in ast.parse(PROBE.read_bytes()).body if isinstance(x,ast.FunctionDef)and x.name=='rides']
    ns=dict(torch=torch,course=r.course,encode=nop,batch=batch)
    exec(compile(ast.Module(body=[node],type_ignores=[]),name(PROBE),'exec'),ns)
    env=SimpleNamespace(rides=ns['rides'])
    cases={};refusals={};ledger={}
    with patch.multiple(r.course,enriched=nop,CourseRide=Single),patch.multiple(retry,observation=nop,batch=batch),(
         patch.multiple(r,pair_env=lambda:env,mknet=build)):
        error=failure(lambda:once(state,history,49,88),'cuda',RuntimeError)
        require('cpu'in error.lower() and len(history)==24 and history[-1][0]=='cpu','different device error')
        refusals['same-object']=dict(error=error,batch=len(history),device=history[-1][0])
        history.clear()
        for bad in ('hidden-training','edited-buffer','wrong-placement'):
            def badnet(weights):
                model=build(weights)
                if bad=='hidden-training':model.op.train()
                elif bad=='edited-buffer':model.offset[0]=1.
                else:model.offset=model.offset.cuda()
                return model
            def check_bad():
                with patch.object(r,'mknet',badnet),g.separate({}):r.mknet(state)
            refusals[bad]=failure(check_bad,'different policy'if bad=='edited-buffer'else'network device or mode')
            require(not history,'dirty input executed')
        for native,d2,gate in ((49,88,True),(50,88,False),(48,87,False)):
            history.clear()
            reference=once(state,history,native,d2,split=True)
            seq=sha(pack(history));history.clear()
            snap={}
            with g.separate(snap):actual=once(state,history,native,d2)
            require(actual==reference and seq==sha(pack(history)) and actual['result']['gate']==gate,'parent or endpoint')
            cases[f'{native}/{d2}']=dict(sha=sha(pack(actual)),order=seq,devices=snap,gate=gate)
        a,b=build(state),build(state)
        a.offset=b.op.weight.view(-1)[1:]
        refusals['shared']=failure(lambda:g.independent(a,b),'shared tensors')
        declaration='1'*64
        calls=[]
        def action(root,report,seed):
            calls.append(seed);history.clear()
            body=once(state,history,49,88)
            path=g.files(root,seed)[0]
            return dict(parent=before,gate=body['result'],control=save(path,body))
        scope=dict(seeds=list(g.SEEDS),maps='synthetic')
        for label in ('ok','second-claim','second-owner','second-external','second-score','removed-pilot','foreign-close',
                      'missing-second','foreign-second','wrong-teacher'):
            folder=BASE/label;root=folder/'cohort';calls.clear()
            with patch.object(g,'BASE',folder/'outer'),patch.object(s,'data',lambda k:root),(
                  patch.object(g.guided,'INDEX',folder/'reservations')),patch.object(s,'roots_gate',action),patch.object(g,'ORIGINAL',action):
                save(root/'registration.json',dict(spec=scope))
                for seed in g.SEEDS:
                    save(root/str(seed)/'A/done.json',dict(semantic=f'p{seed}',dev=dict(weights=before)))
                addresses={str(seed):sha(pack(g.request(root,scope,seed,declaration))) for seed in g.SEEDS}
                def launch():
                    with g.install(declaration,addresses):
                        return [s.roots_gate(root,scope,seed)for seed in scope['seeds']]
                if label in ('missing-second','foreign-second','wrong-teacher'):
                    if label=='missing-second':addresses.pop('96102')
                    elif label=='foreign-second':addresses['96102']=addresses['96101']
                    else:
                        teacher=root/'96102/A/done.json'
                        teacher.rename(teacher.with_name('before.json'))
                        save(teacher,read(root/'96101/A/done.json'))
                    refusals[label]=failure(launch,'incomplete pilot' if label=='missing-second' else 'changed pilot subject')
                    require(not calls and not any(p.exists()for n in g.SEEDS for p in g.files(root,n)),'second subject not protected')
                    continue
                token=root/'96102/A/B06/dev-start.json'
                match={'second-claim':g.files(root,96102)[3],'second-owner':g.guided.owner.witness(token),
                       'second-external':g.guided.booking(token),'second-score':token.parent/'score.json'}
                if label in match:
                    save(match[label],dict(damaged=True))
                    refusals[label]=failure(launch,'prior')
                    require(not calls and not any(p.exists()for p in g.files(root,96101)),'late rejection')
                    continue
                actual=launch()
                require(tuple(calls)==g.SEEDS,'two pilots')
                pilot,_,_,_,closed=g.files(root,96101)
                if label=='removed-pilot':
                    pilot.rename(pilot.with_name('retained-pilot.json'))
                    refusals[label]=failure(lambda:g.verify(root,scope,96101,declaration,addresses),'missing pilot')
                elif label=='foreign-close':
                    closed.rename(closed.with_name('retained-close.json'))
                    save(closed,read(g.files(root,96102)[-1]))
                    refusals[label]=failure(lambda:g.verify(root,scope,96101,declaration,addresses),'wrong pilot close')
                else:
                    require(actual==[g.verify(root,scope,seed,declaration,addresses)for seed in g.SEEDS],'verification')
                    ledger={str(n):digest(g.files(root,n)[-1]) for n in g.SEEDS}
                refusals['repeat-'+label]=failure(launch,'prior')
                require(tuple(calls)==g.SEEDS,'pilot repeated')
    require(not history or len(history)==59,'final sample')
    require(s.early.initial_weights(state)==before and g.pin.verify()==g.PRE,'drift')
    return dict(code=digest(ENTRY),kernel=digest(g.ENTRY),probe=CHECK,model=before,comparison=cases,refused=refusals,pilots=ledger)
if __name__=='__main__':
    proof=run()
    print(name(BASE),save(BASE/'verified.json',proof),len(proof['refused']),flush=True)
