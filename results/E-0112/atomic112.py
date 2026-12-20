"""Defensive H-02 installation after verified disk read. Validate against detached destinations before touching live tensors."""
from coverage112 import *
import stream112,coverage112
SAFETY=X/'checks/destination'/digest(Path(__file__))[:10]
def shell(l):
    s=copy.copy(l)
    s.net,s.optim,s.rng=copy.deepcopy((l.net,l.optim,l.rng))
    require(all(x is not y for x,y in zip(s.net.parameters(),l.net.parameters(),strict=True)),'shadow weights')
    require(s.rng is not l.rng and s.optim is not l.optim,'shadow RNG')
    return s
def fit_target(l,st):
    v=l.net.state_dict()
    require(v.keys()==st['net'].keys(),'model keys')
    for k,t in v.items():
        w=st['net'][k]
        require(w.shape==t.shape and w.dtype==t.dtype and w.layout==t.layout,'incompatible tensor '+k)
def check_live(l,st,q=None,weights_only=False):
    if weights_only:
        require(not l.optim.state and not l.updates and not l.commands,'expected fresh')
        require(q is None,'weights transfer cannot restore a queue')
    fit_target(l,st)
    if q is not None:
        require(st['queue']['rng'].keys()==q.rng.keys(),'rng fields')
        require(st['queue']['i']==st['counters']['groups'],'queue mismatch')
    saved=globals_rng()
    try:
        dry=shell(l)
        if q is not None:
            dry_q=copy.deepcopy(q)
            h=stream112.install(dry,dry_q,st)
            require(fingerprint(full(dry,dry_q,h))==fingerprint(st),'shadow state')
        else:
            storage.apply(dry,st,weights_only)
            require(net_digest(dry.net)==initial_weights(st['net']),'shadow network')
    finally:apply_rng(saved)
def install_safe(l,q,st):
    check_live(l,st,q)
    return stream112.install(l,q,st)
def weights_safe(l,st):
    check_live(l,st,weights_only=True)
    storage.apply(l,st,True)
def proof():
    setup()
    cfg=read(HEAD/'registration.json')['spec']['programs'][D25][0]
    m,st,tape,info=verified_end(HEAD,'A',D25,65536)
    p,baseline=early_source('A')
    layout,fmt=bundle(LAYOUT,'A')
    require(cfg['budget']==65536 and m['identity']['parent']==p,'signed donor')
    reg=pin(SAFETY,dict(goal='failure before any live component mutates, including RNG',donor=receipt(m),
               source=p,layout=fmt['raw'],device=profile(torch)),CODE_COV+[Path(__file__)])
    def make_new():
        q,rows=configure(cfg,layout,None)
        l=new_learner(baseline['net'],cfg)
        choose(q,cfg,None)
        return l,q
    def wrong(how):
        l,q=make_new()
        if how=='used':l.commands=1
        if how=='schema':q.rng['foreign']=random.Random(412)
        v=st
        if how in ('invalid_tail','counter','sampler'):
            v=copy.deepcopy(st)
            if how=='invalid_tail':
                key=list(v['net'])[-1]
                v['net'][key]=torch.zeros(27)
            elif how=='counter':v['counters']['groups']+=1
            else:
                key=next(iter(v['queue']['rng']))
                v['queue']['rng'][key]=(3,(12,13),None)
        return l,q,v
    rejects={}
    for how in ('used','schema','invalid_tail','counter','sampler'):
        verdict={}
        for secure in (False,True):
            l,q,v=wrong(how)
            sig=lambda:{k:fingerprint(val)for k,val in full(l,q,{}).items()}
            before=sig()
            try:
                if how in ('used','invalid_tail'):
                    if secure:weights_safe(l,v)
                    else:storage.apply(l,v,True)
                else:(install_safe if secure else stream112.install)(l,q,v)
            except (ValueError,TypeError,RuntimeError,KeyError,IndexError) as err:
                after=sig();changed=[k for k in before if before[k]!=after[k]]
                verdict['guarded' if secure else 'original']=dict(error=str(err)[:160],changed=changed)
                require(not secure or not changed,'changed on refusal '+how)
            else:raise ValueError('accepted invalid input '+how)
        rejects[how]=verdict
    require(all('net' in rejects[k]['original']['changed']for k in ('used','schema')),'target mismatch not seen')
    l,q=make_new();before=capture(l)
    weights_safe(l,st);now=capture(l)
    require(fingerprint(now['net'])==fingerprint(st['net']) and not l.optim.state and
            all(fingerprint(before[k])==fingerprint(now[k])for k in before if k!='net'),'weight transfer')
    l,q=make_new();h=install_safe(l,q,st)
    require(fingerprint(full(l,q,h))==fingerprint(st),'valid receipt')
    result=dict(registration=reg,tests=rejects,valid_weights=True,full=fingerprint(st),weights=net_digest(l.net))
    save(SAFETY/'verified.json',result)
    print(name(SAFETY),{k:v['original']['changed']for k,v in rejects.items()},'guarded no writes')
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='check':proof()
    elif phase=='extend':
        with patch.object(coverage112,'install',install_safe):
            if len(sys.argv)==2:
                proof_file=SAFETY/'verified.json'
                require(read(proof_file)['registration']==digest(SAFETY/'registration.json'),'test guard')
                with patch.object(coverage112,'CODE_COV',CODE_COV+[Path(__file__),proof_file]):sign_extra()
                run_pair(Path(__file__),EXTRA_H19,['extend'])
            else:extend(sys.argv[2])
    else:raise ValueError(phase)
