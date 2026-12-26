"""H-40. Same trainable objects, wrong gradient hook. All snapshots are opened read-only."""
from scope112 import *
import cutlist112
import pinnedpicks112 as pin
BEFORE=pin.verify()
import linkedtests112 as test,maskstate112 as guard
import contextlib,copy
ENTRY=Path(__file__);BASE=X/'checks/late-mask-transfer'/digest(ENTRY)[:10]
s=test.s;torch=s.torch;fg=test.fg
def receiving(k,cfg,st,layout,fault):
    closed=k in test.ALLOWED
    c=copy.deepcopy(cfg)
    if closed:
        cols=test.base.cols_for(k);units=c['inputs'].get('units')
        if fault=='wrong'and k=='T46':
            units[0]=min(set(range(128))-set(units))
        l=test.fit_receiver(k,c,st);q=None
        if fault=='wrong'and k!='T46':
            l=fg.fit.Fitting(None,seed=c['seed'],rate=st['adam']['param_groups'][0]['lr'])
            cols[0]=min(set(range(627))-set(cols));test.base.limit_model(l.net,cols)
    else:
        cols,units=guard.declaration(c)
        if fault=='wrong' and cols:cols[0]=min(set(range(627))-set(cols))
        l,q=test.audit.receiver(c,layout)
        if fault=='wrong' and cols is None:
            next(iter(l.net.parameters())).register_hook(lambda x:-x)
    prior=[n for n,p in l.net.named_parameters()if p.requires_grad]
    if fault=='missing':
        # Rebuild a fresh recipient with the same requires_grad flags, no hooks.
        require(cols is not None,'missing test on open model')
        l.net=fg.fit.Navigator().cuda()
        for n,t in l.net.named_parameters():t.requires_grad_(n in prior)
        l.optim=torch.optim.Adam(l.net.parameters(),lr=st['adam']['param_groups'][0]['lr'])
    if fault=='disabled':next(p for p in l.net.parameters()if p.requires_grad).requires_grad_(False)
    if fault!='disabled':require(prior==[n for n,p in l.net.named_parameters()if p.requires_grad],'changed flags')
    return l,q
def exercise(tag,layout):
    matched=tag=='matched-R40';k='R40'if matched else tag
    closed=k in test.ALLOWED
    table={}
    for mode in ('binding-only','mask-check'):
        trials={}
        for fault in ('valid','wrong','disabled' if k=='R40'else'missing'):
            record=[]
            with contextlib.ExitStack()as stack:
                stack.enter_context(test.link.install())
                stack.enter_context(test.trace.install() if k=='M1'else test.audit.fix.install())
                stack.enter_context(fg.install(test.ALLOWED))
                if mode=='mask-check':stack.enter_context(guard.install(record))
                if matched:
                    data,cfg=test.audit.release(k,'0')
                else:
                    d,cfg,receipt=test.point(k)
                    data=(fg.fit.obtain if closed else s.obtain)(d,cfg)
                    require(s.receipt(data[0])==receipt,'different generation')
                st=data[1];l,q=receiving(k,cfg,st,layout,fault)
                for p in l.net.parameters():p.grad=torch.full_like(p,2.)
                addresses=[(p.grad,s.fingerprint(p.grad))for p in l.net.parameters()]
                source=fg.fix.parts(st)
                def view():return fg.fix.parts(l.state() if closed else s.full(l,q,{}))
                before=view()
                try:
                    if closed:l.restore(st)
                    else:s.install(l,q,st)
                except (ValueError,RuntimeError)as ex:
                    require(mode=='mask-check'and fault!='valid'and not record and view()==before,'wrong rejection '+str(ex))
                    require(str(ex).startswith(('gradient binding ','disabled parameter','unexpected mask')),'unrelated rejection')
                    trials[fault]=dict(refusal=str(ex))
                else:
                    require(mode=='binding-only'or (fault=='valid'and len(record)==1),'wrong acceptance')
                    trials[fault]=dict(accepted=True,key=data[0]['semantic'],probe=record)
                require(fg.fix.parts(st)==source and all(p.grad is g and s.fingerprint(g)==h for p,(g,h)in
                        zip(l.net.parameters(),addresses,strict=True)),'changed input/gradient')
        table[mode]=trials
    require(table['binding-only']['valid']['key']==table['mask-check']['valid']['key'],'different input')
    return table
def run():
    require(not BASE.exists(),'already tested')
    files=[ENTRY,pin.ENTRY,guard.ENTRY,test.ENTRY,fg.ENTRY,test.link.ENTRY,test.audit.ENTRY,test.trace.ENTRY,test.trace.sf.HERE,
           *[X/(k+'112.py')for k in test.audit.CODES]]
    code={name(p):digest(p) for p in files}
    s.setup()
    layout=test.audit.read_layout();out={}
    for k in ('W44','W45','T46','R40','matched-R40','R48','RN49','M1'):
        v=exercise(k,layout)
        out[k]=save(BASE/(k+'.json'),v)
        print(k,out[k],flush=True)
    require(all(digest(D/f)==h for f,h in code.items())and pin.verify()==BEFORE,'code')
    print(name(BASE),save(BASE/'verified.json',dict(records=out,ledger=test.audit.SIGNED,code=code,resolution=BEFORE,
          scope='Only registration-bound restore, activation flags, hooks and synthetic nonzero tensor derivatives; no real inference or update.')))
if __name__=='__main__':run()
