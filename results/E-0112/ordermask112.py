"""Control the exact matched R48/RN49/M1 restore path used by H-04. No forward, learning or scoring."""
from scope112 import *
import cutlist112
import pinnedpicks112 as pin
PRE=pin.verify()
import maskstate112 as guard,linkedtests112 as test
import copy,contextlib
ENTRY=Path(__file__);BASE=X/'checks/order-mask'/digest(ENTRY)[:10]
LEDGER=X/'checks/late-totals/2414dfb569/5.json'
CONTROL=X/'checks/successive-inputs/e299d1b4a7/input-5'
ROOT_SHA='fd17a767244950caa3f3e3c04c0be9eb4f2a50d4aba30708c28b862f318e00bf'
ORDER_SHA='789c5c887f3c5db621ee9a33b9d0eaed0143ccde1f61bf056d112b1eb2c5052d'
s=test.s;fg=test.fg
@contextlib.contextmanager
def install(events,masked,teacher):
    with test.link.install(),test.audit.fix.install(events),fg.install({},teacher),guard.install(masked):
        yield
def trial(k,layout):
    row,=read(LEDGER)['stages'][k]['points']
    p=CONTROL/k/'matched'/(k+'-g17')/'contract.json'
    require(name(p)==row['locus']and p.resolve()==p and digest(p)==row['sha'],'contract source')
    cfg=read(p)
    require(cfg['registration']==ROOT_SHA and cfg['limit']==17 and cfg['units'] is None
            and len(cfg['allowed'])==dict(R48=32,RN49=20,M1=1)[k],'matched')
    cases={}
    for mode in ('valid','bad-column','receiver'):
        events=[];masks=[];teacher=[]
        with install(events,masks,teacher):
            res=s.obtain(p.parent,cfg,False)
            require(s.receipt(res[0])==row['receipt'],'generation')
            data=res[1];original=fg.fix.parts(data)
            learner,q=test.audit.receiver(cfg,layout)
            cols=cfg['allowed'].copy()
            if mode=='bad-column':cols[0]=min(set(range(627))-set(cols))
            test.base.limit_model(learner.net,cols,cfg['units'])
            if mode=='receiver':q.rng['foreign']=s.random.Random(3)
            before=fg.fix.parts(s.full(learner,q,{}))
            try:h=s.install(learner,q,data)
            except ValueError as ex:
                require(mode!='valid' and str(ex)==('queue binding'if mode=='receiver'else'gradient binding head.0.weight'),'wrong failure '+str(ex))
                require(not events and not masks and before==fg.fix.parts(s.full(learner,q,{})),'state changed')
                cases[mode]=dict(refusal=str(ex))
            else:
                require(mode=='valid'and events==[res[0]['semantic']]and len(masks)==1 and not teacher,'acceptance')
                require(fg.fix.parts(s.full(learner,q,h))==original,'changed state')
                cases[mode]=dict(receipt=row['receipt'],masks=masks)
            require(fg.fix.parts(data)==original,'source mutation')
    return cases
def run():
    require(not BASE.exists()and digest(CONTROL/'registration.json')==ROOT_SHA and digest(LEDGER)==ORDER_SHA,'signed input')
    files=[ENTRY,pin.ENTRY,guard.ENTRY,test.ENTRY,fg.ENTRY,test.link.ENTRY,test.audit.ENTRY,*[X/(k+'112.py')for k in test.audit.CODES]]
    code={name(p):digest(p) for p in files}
    s.setup()
    layout=test.audit.read_layout()
    data={k:trial(k,layout)for k in ('R48','RN49','M1')}
    require(pin.verify()==PRE and all(digest(D/n)==h for n,h in code.items()),'software change')
    print(name(BASE),save(BASE/'verified.json',dict(records=data,ledger=ORDER_SHA,registration=ROOT_SHA,code=code,resolution=PRE)))
if __name__=='__main__':run()
