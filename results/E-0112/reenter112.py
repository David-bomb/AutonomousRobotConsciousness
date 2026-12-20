"""H-02. Standalone replay of a committed D25 batch boundary on a fresh instance."""
from sources112 import *
import stream112,contextlib
HOME=X/'checks/d25-continuation'/digest(Path(__file__))[:10]
def run():
    setup()
    cfgs=read(HEAD/'registration.json')['spec']['programs'][D25]
    old=cfgs[0];cfg=cfgs[1]
    require(old['budget']==65536 and cfg['budget']==131072,'cuts')
    old_m,st,old_t,proof=verified_end(HEAD,'A',D25,old['budget'])
    expected=read(HEAD/'A'/tag(D25,cfg['budget'])/'contract.json')
    rules=read(HEAD/'A'/tag(D25,old['budget'])/'contract.json')
    receipt0=receipt(old_m)
    parent,src=early_source('A')
    layout,rec=bundle(LAYOUT,'A')
    require(rules['parent']==parent and expected['parent']==old_m['semantic'] and expected['prefix']==sha(old_t),'line')
    reg=pin(HOME,dict(teacher=parent,cuts=[old,cfg],committed=receipt0,expected=expected,device=profile(torch),archive=digest(A/'seal.json'),
            task='clean process, preflight transfer alone, resume all six components at 65536, replay next complete block'),
            [*RETRY_CODE,X/'sources112.py',X/'materials112.py',X/'fastfit112.py',Path(__file__),HEAD/'registration.json'])
    q,rows=configure(old,layout,None)
    l=new_learner(src['net'],old)
    require(not l.optim.state and net_digest(l.net)==initial_weights(src['net']) and not l.updates and not l.commands,'weights only')
    choose(q,old,None)
    require(rules['tasks']==sha(pack(rows)) and rules['before']==fingerprint(full(l,q,{})),'origin without old Adam')
    h=install(l,q,st)
    choose(q,cfg,None)
    require(expected['tasks']==sha(pack(rows)) and expected['before']==fingerprint(full(l,q,h)),'state input')
    fit=fast(l,cfg) or fitter(cfg,src['net'])
    get=collector(l,cfg)
    hook=temperature(l,cfg)
    try:train,probe=sample_groups(l,q,h,cfg,rows,fit=fit,collect=get,verbose=True)
    finally:
        if hook:hook.remove()
    state=full(l,q,h)
    tape=old_t+tape_text(train)
    info=dict(probe=probe,stats=stats_of(train))
    target=verified_end(HEAD,'B',D25,cfg['budget'])
    test=dict(registration=reg,branch='replay',budget=cfg['budget'],unit='groups',parent=old_m['semantic'],prefix=sha(old_t),width=4,codec='zlib',seed=95002)
    where=HOME/'copy'
    fresh=obtain(where,test,False)
    if not fresh:fresh=commit(where,test,state,tape,info)
    require(fingerprint(fresh[1])==fingerprint(state) and fresh[2]==tape and info==fresh[3],'own proof')
    ok={k:fingerprint(state[k])==fingerprint(target[1][k])for k in state}
    ok.update(prefix=tape.startswith(old_t),tape=tape==target[2],information=info==target[3])
    require(all(ok.values()),str(ok))
    save(HOME/'verified.json',dict(registration=reg,reference=receipt(target[0]),verified=ok,extra=info,weights_only_exact=True,
                   boundary=receipt0,final=receipt(fresh[0]),end=fresh[0]['end']))
    print(name(HOME),ok,info['stats'])
if __name__=='__main__':run()
