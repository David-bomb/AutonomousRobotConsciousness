"""M-17. Verify object ownership against the live pooled training protocol. Only isolated, explicitly supplied copies."""
from atomic112 import *
import atomic112
HERE=Path(__file__)
WORK=X/'checks/online-ownership'/digest(HERE)[:10]
def moment_dimensions(learner,st):
    if not st['adam']['state']:return
    state=st['adam']['state'];groups=st['adam']['param_groups']
    require(len(groups)==len(learner.optim.param_groups),'groups')
    target={k:p for a,b in zip(groups,learner.optim.param_groups,strict=True)for k,p in zip(a['params'],b['params'],strict=True)}
    require(set(state)<=target.keys(),'parameter keys')
    for k,j in state.items():
        p=target[k]
        require(j.keys()>={'step','exp_avg','exp_avg_sq'}and j['step'].ndim==0 and int(j['step'])>=0,'moment clock')
        for label in ('exp_avg','exp_avg_sq'):
            value=j[label]
            require(p.shape==value.shape and p.dtype==value.dtype and bool(torch.isfinite(value).all()),'moment dimensions')
        require(not bool((j['exp_avg_sq']<0).any()),'bad variance')
def separated(learner,q,st):
    moment_dimensions(learner,st)
    return atomic112.install_safe(learner,q,copy.deepcopy(st))
def check():
    setup()
    cfg=read(HEAD/'registration.json')['spec']['programs'][D25]
    donor,source,prior,_=verified_end(HEAD,'A',D25,65536)
    target=verified_end(HEAD,'A',D25,131072)
    copies=[json.loads(line)for line in target[2][len(prior):].splitlines()[:16]]
    require(target[2].startswith(prior)and len(copies)==16,'reference')
    layout,fmt=bundle(LAYOUT,'A')
    _,initial=early_source('A')
    reg=pin(WORK,dict(donor=receipt(donor),target=receipt(target[0]),positions=16,mode='before and after isolated restore, exact full first update',
                     layout=fmt['raw'],device=profile(torch)),[HERE,Path(atomic112.__file__),X/'stream112.py',X/'engine112.py',HEAD/'registration.json'])
    def test(st,install):
        q,rows=configure(cfg[0],layout,None);l=new_learner(initial['net'],cfg[0])
        choose(q,cfg[0],None)
        h=install(l,q,st)
        first=fingerprint(full(l,q,h))
        require(first==fingerprint(source),'state')
        live=[v['step']for v in l.optim.state.values()];given=[v['step']for v in st['adam']['state'].values()]
        shared=sum(a.data_ptr()==b.data_ptr() for a,b in zip(live,given,strict=True))
        choose(q,cfg[1],None)
        train,proof=sample_groups(l,q,h,cfg[1],rows,limit=q.i+16,collect=collector(l,cfg[1]),fit=fitter(cfg[1],initial['net']))
        require(copies==train,'actual 16 groups')
        result=full(l,q,h)
        changed=[k for k in st if fingerprint(st[k])!=fingerprint(source[k])]
        return dict(alias=shared,changed=sorted(changed),given=sorted(set(map(int,given))),live=sorted(set(map(int,live)))),dict(proof=proof,
                    final={k:fingerprint(v) for k,v in result.items()},tape=sha(pack(train)),initial=first,steps=train[-1]['updates'])
    old=test(copy.deepcopy(source),atomic112.install_safe)
    require(old[0]['alias']and old[0]['changed']==['adam'],'no shared Adam step')
    memo=copy.deepcopy(source)
    first=test(memo,separated);repeat=test(memo,separated)
    second=verified_end(HEAD,'B',D25,65536)
    fresh=test(second[1],separated)
    require(first==repeat==fresh and first[1]==old[1]and not first[0]['changed']and not first[0]['alias'],'copy correctness')
    require(receipt(verified_end(HEAD,'A',D25,65536)[0])==receipt(donor)==receipt(second[0]),'disk')
    proof=dict(registration=reg,original=old[0],protected=first[0],repeated_input=repeat[0],fresh_input=fresh[0],learning=first[1])
    save(WORK/'verified.json',proof);print(name(WORK),old[0],first[0],first[1]['steps'])
if __name__=='__main__':check()
