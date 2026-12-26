"""M-31. Derive initial state fingerprints independently from the recorded seed. No rollouts or training."""
from scope112 import *
import cutlist112
import spread112 as subjects,early112 as base
ENTRY=Path(__file__);BASE=X/'checks/initial-weights'/digest(ENTRY)[:10]
def initial(seed,alg):
    base.setup(seed)
    obj=base.model(alg)
    require(not obj.optim.state and not obj.commands and not obj.updates and base.learning.SEED==seed,'fresh actor')
    v=base.capture(obj)
    return dict(initial=base.fingerprint(v),weights=base.net_digest(obj.net),components={k:base.fingerprint(x)for k,x in v.items()})
def test(subject,seed,arm,master=None):
    path=subject/'registration.json';config=read(path);root=subject/arm
    baseplan=read(base.ROOT/'registration.json')
    if master is not None:
        subjects.check_subject(config,baseplan,seed)
        require(master==config['master']and config['ordering']==baseplan['ordering'],'wrong independent run')
    else:
        require(config==baseplan and seed==95002,'initial reference')
    require(base.profile(base.torch)==config['environment'] and config['seed']==seed,'environment')
    for f,h in (config['code']|config['data']).items():
        require(digest(D/f)==h,'changed code '+f)
    checks={}
    for i,stage in enumerate(base.STAGES[:5]):
        t=read(root/stage/'contract.json');rules=baseplan['base'][i]
        require(t['registration']==digest(path)and t['seed']==rules['seed']and t['budget']==65536,'contract')
        old=read(base.ROOT/'A'/stage/'contract.json')
        fields=('current','seed','data','budget','initdeck','kind')
        require(all(t[k]==old[k]for k in fields),'different maps or deck')
        checks[stage]={k:t[k]for k in fields}
    s=initial(seed,'sarsa');g=initial(seed,'grpo')
    s1=read(root/'S1/contract.json');b0=read(root/'B00.json');b1=read(root/'B01/contract.json')
    require(s1['initial']==s['initial']and s1['parent']=='RANDOM','S1 fresh fingerprint')
    require(b0['fresh']==g['initial']==b1['initial']and b0['weights']==g['weights'] and digest(root/'B00.json')==b1['parent'],'B00 fresh fingerprint')
    return dict(seed=seed,reg=digest(path),teacher=s,actor=g,source=checks,metadata=sha(pack(b0)),done=digest(root/'done.json'))
def run(mode):
    base.setup();spec=subjects.ready()
    control=[test(base.ROOT,95002,a)for a in 'AB']
    require(control[0]==control[1],'initial pair')
    tag=save(BASE/'reference.json',dict(control=control[0],entry=digest(ENTRY),main=spec,source=digest(Path(subjects.__file__))))
    print(name(BASE),tag,'95002 strict original',flush=True)
    if mode=='original':return
    require(mode=='subjects','mode')
    root,reg,plan=subjects.config('roots')
    results={str(s):test(root/str(s),s,'A',reg)for s in plan['seeds']}
    for key in ('teacher','actor'):
        values=[x[key]['weights']for x in [control[0],*results.values()]]
        require(len(set(values))==len(values),'seed collision')
    require(all(v['source']==control[0]['source']for v in results.values()),'deck changed')
    print(name(BASE),save(BASE/'verified.json',dict(reference=tag,master=reg,results=results,
        scope='Initial tensors and fresh states; five scheduled decks. No evaluation or selection.')))
if __name__=='__main__':run(sys.argv[1])
