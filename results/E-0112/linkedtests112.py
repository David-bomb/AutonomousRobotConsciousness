"""H-40. Probe identities and installed masks on separate, untrained destinations.
The artificial cotangent goes directly to leaf tensors. No network forward or optimizer step.
"""
from scope112 import *
import cutlist112
import restorechecks112 as audit,linkedparams112 as link,fitguard112 as fg,traceguard112 as trace
import contextlib,copy
s=audit.s;base=audit.m.base;torch=s.torch
ENTRY=Path(__file__);BASE=X/'checks/late-parameter-binding'/digest(ENTRY)[:10]
ALLOWED={'W44':[6],'W45':[6],'T46':[6,7,8]}
PREFERRED={s.V/'service_head_training.py':'8e41bdcf3bd81f793c45553c565777ce0546ee7b6804263271e2f4852126e251',
           s.V/'service_start_units.py':'e213cc3c25df991d68a42ebb2dc421b180d66e23e23b230a69e85b8a95236f49',
           s.V/'service_window_training.py':'213a6b6dc12a8838e2271f9205268c00d401ad29e51b31898aeea8fd88d6f158'}
def fit_receiver(k,cfg,st):
    rate=st['adam']['param_groups'][0]['lr']
    model=fg.fit.Fitting(None,seed=cfg['seed'],rate=rate)
    c=base.cols_for(k);units=cfg['inputs'].get('units')
    if k=='T46':
        # The real initializer sets the hooks on CPU before transfer and rebuilds Adam afterwards.
        # Its weight initializer uses data. Load overwrites all those tensors, so no data are needed here.
        model.net=fg.fit.Navigator().eval()
        base.limit_model(model.net,c,units)
        model.net=model.net.cuda()
        model.optim=torch.optim.Adam(model.net.parameters(),lr=rate)
    else:base.limit_model(model.net,c)
    require([i for i,p in enumerate(model.net.parameters())if p.requires_grad]==ALLOWED[k],'expected fit slots')
    return model
def point(k):
    ledger=audit.TABLE/'9.json';require(digest(ledger)==audit.SIGNED['9'],'ledger')
    a=read(ledger)['stages'][k]['points'][0];p=D/a['locus']
    require(p.is_relative_to(X/'late'/k/'A')and p.resolve()==p and digest(p)==a['sha'],'contract')
    cfg=read(p)
    require(cfg['registration']==digest(X/'late'/k/'registration.json'),'signature')
    return p.parent,cfg,a['receipt']
def compare(k,layout):
    closed=k in ALLOWED
    d,cfg,receipt=point(k)
    output={}
    for mode in ('original','protected'):
        trials={}
        for fault in ('valid','unlinked','reverse','repeated','short'):
            events=[]
            with contextlib.ExitStack()as stack:
                if mode=='protected':
                    stack.enter_context(link.install())
                    if closed:stack.enter_context(fg.install(ALLOWED,events))
                    elif k=='M1':stack.enter_context(trace.install(events))
                    else:stack.enter_context(audit.fix.install(events))
                row=(fg.fit.obtain if closed else s.obtain)(d,cfg)
                require(s.receipt(row[0])==receipt,'release')
                st=row[1];source=audit.fix.parts(st)
                if closed:
                    l=fit_receiver(k,cfg,st)
                    cols=base.cols_for(k);units=cfg['inputs'].get('units')
                    def snap():return audit.fix.parts(l.state())
                else:
                    l,q=audit.receiver(cfg,layout);cols=cfg['options']['parameter_mask'];units=cfg['options']['units']
                    def snap():return audit.fix.parts(s.full(l,q,{}))
                before_mask=link.mask(l.net,cols,units)
                values=l.optim.param_groups[0]['params']
                if fault=='unlinked':
                    # Supply a fresh optimizer on another model, same order, shapes, scalar options, devices.
                    other=copy.deepcopy(l.net)
                    values[:]=list(other.parameters())
                elif fault=='reverse':values[:]=list(reversed(values))
                elif fault=='repeated':values[-1]=values[0]
                elif fault=='short':values.pop()
                before=snap();torch_rng=s.fingerprint(s.globals_rng())
                try:
                    if closed:l.restore(st)
                    else:s.install(l,q,st)
                except (ValueError,TypeError,RuntimeError,KeyError)as exc:
                    require(fault!='valid','valid rejection '+str(exc))
                    after=snap()
                    if mode=='protected':
                        require(str(exc)=='foreign or reordered parameters'and before==after and not events and
                                s.fingerprint(s.globals_rng())==torch_rng,'wrong refusal '+str(exc))
                    trials[fault]=dict(error=str(exc)[:152],changed=sorted(x for x in before if before[x]!=after[x]))
                else:
                    require(mode=='original'or fault=='valid','bad acceptance')
                    require(mode=='original'or events==[receipt['key']],'unconfirmed restoration')
                    require(link.mask(l.net,cols,units)==before_mask,'mask changed')
                    trials[fault]=dict(accepted=True,mask=before_mask)
                require(audit.fix.parts(st)==source,'source mutation')
        require(trials['valid']['accepted']and (mode=='protected'or trials['unlinked'].get('accepted')),'no reproduction')
        output[mode]=trials
    require(output['original']['valid']==output['protected']['valid'],'valid mismatch')
    return dict(cases=output,receipt=receipt)
def run():
    require(not BASE.exists()and all(digest(p)==h for p,h in PREFERRED.items()),'destination or preferred version')
    files=[*PREFERRED,ENTRY,link.ENTRY,audit.ENTRY,fg.ENTRY,trace.ENTRY,trace.sf.HERE,X/'latefit112.py',*[X/(k+'112.py')for k in audit.CODES]]
    code={name(p):digest(p) for p in files}
    s.setup()
    layout=audit.read_layout();out={}
    for k in ('W44','W45','T46','R40','R48','M1'):
        point_result=compare(k,layout)
        out[k]=save(BASE/(k+'.json'),point_result)
        print(k,out[k],point_result['cases']['protected']['valid']['mask'],flush=True)
    require(all(digest(D/f)==h for f,h in code.items()),'changed code')
    print(name(BASE),save(BASE/'verified.json',dict(records=out,ledger=audit.SIGNED['9'],code=code,
        scope='Isolated installations of signed A generations. T46 uses a fresh CPU network, actual unit indices and registered limited hook before CUDA. No materialization of the data-dependent initialization, forward, training or historical failure inference.')))
if __name__=='__main__':run()
