"""H-30, M-22. Verify the sources explicitly bound before opening the per-arm read window.
Does not claim a complete record of all pre-hook system calls or an absence of transitory edits.
"""
from scope112 import *
import boundaryreads112 as br,readproof112 as routes,access112 as raw
import collections
HERE=Path(__file__);OUT=X/'checks/prerequisites'/digest(HERE)[:10]
MATERIALS=set(raw.PLAIN)
SPECIFIC={name(e(109)/'archive-v1/manifest.json'),name(X/'archive-v1/seal.json')}
AMEND={'roads/endpoint-bank/STOP','suffix-eligibility/STOP','suffix-eligibility/registration.json'}
COMMON={'resolved.json','dependencies.json','early/registration.json','late-plan/schedule.json','late-plan/verified.json'}
def classify(k):
    routes.canonical(k)
    p=D/k
    require(name(p)==k and permitted(p),'path')
    if p.suffix=='.py':
        require(p.is_relative_to(R)or p.is_relative_to(D/'maze'),'code area')
        return 'code'
    if k in MATERIALS:return 'development' if '/dev.' in k else 'base'
    if k in SPECIFIC:return 'sealed-metadata'
    require(p.is_relative_to(X),'undeclared external report '+k)
    path=p.relative_to(X).as_posix()
    if path in COMMON:return 'schedule'
    if path in AMEND:return 'refusal'
    if path.startswith('checks/') and p.suffix=='.json':
        require(not any(w in path.lower()for w in ('verification.json','summary.json','/training-data/','/held/','/raw/')),'aggregate')
        require(not {'A','B','sync'}.intersection(path.split('/')),'arm input')
        return 'diagnostic-reference'
    raise ValueError('unreviewed registration input '+k)
def negative():
    bad=['results/E-0103/through-leader-family-verification.json','results/E-0103/service-specialists/result.json',
       'results/E-0103/orientation37-sources/result.json','results/E-0103/events.jsonl',
       name(X/'checks/example/summary.json'),name(X/'checks/xyz/B/read.json'),name(X/'early/B/state.pt'),
       name(X/'portable-v1/policies-M1.zip'),name(X/'historical-experience/old/bank.json'),
       name(X/'checks')+'/../archive-v1/seal.json','results/E-0103/other.py.json']
    failures={}
    for p in bad:
        try:classify(p)
        except ValueError as ex:failures[p]=str(ex)
        else:raise ValueError('accepted '+p)
    return failures
def verify(target):
    require(digest(Path(br.__file__))=='21b0a6bbf10b0013dccdd55f35a7ff4c508b372561386f98f0d16b7ce58b0137','reader')
    routes.approved(target)
    outputs=[]
    for f in br.OUT.glob('????????????????.json'):
        if not re.fullmatch('[a-f0-9]{16}',f.stem):continue
        dep=read(f)
        if target not in dep['endpoints'] or not dep['nodes'][target]['complete']:continue
        require(f.stem==digest(f)[:16]and dep['check']==digest(Path(br.__file__)),'read report')
        outputs.append((f,dep))
    require(outputs,'need a completed read-boundary trace '+target)
    f,graph=max(outputs,key=lambda r:(len(r[1]['nodes']),r[0].stem))
    nodes={};declarations={};kinds={};c=collections.Counter()
    def node(k):
        if k in nodes:return
        routes.approved(k)
        r=graph['nodes'][k]
        n=D/r['file']
        require(n.parent==br.OUT/'nodes'/k and n.stem==r['hash'][:14] and digest(n)==r['hash'],'proof path')
        obs=read(n);root=X/k;reg=root/'registration.json'
        require(obs['root']==k and r['complete'] and not obs['archive_inputs']and digest(reg)==obs['registration'],'registered '+k)
        t=read(reg)
        sign={};channels=[]
        for what in ({'early':('code','data'),'ppo':('code','inputs')}.get(k,('source',))):
            require(isinstance(t[what],dict) and t[what],'missing source '+k)
            channels.append(what)
            for p,h in t[what].items():
                cat=classify(p)
                if p not in declarations:
                    require((D/p).resolve()==D/p and digest(D/p)==h,'stale reference '+p)
                    declarations[p]=h;kinds[p]=cat
                require(declarations[p]==h,'reference mismatch '+p)
                sign[p]=cat;c[cat]+=1
        require('code'in sign.values(),'no bound code')
        both=sorted(set(sign)&set(obs['external']))
        nodes[k]=dict(reg=obs['registration'],channels=channels,sources=sign,in_post_hook=both,observations=r['observations'],flags=r['flags'])
        for prior in r['from_workers']:node(prior)
    node(target)
    require('early' in nodes and 'regenerated-root' in graph['nodes'][target]['flags'],'ancestry')
    verify=dict(code=digest(HERE),report=name(f),root=target,graph=digest(f),nodes=nodes,tests=negative(),sha256=declarations,
        occurrence=c,unique=collections.Counter(kinds.values()),limit='Explicit bindings of all material ancestors including metadata and code. No proof about undeclared pre-hook actions, old selection of fixed hyperparameters or temporary changes.')
    path=OUT/target/'verified.json';save(path,verify)
    print(name(path),len(nodes),verify['unique'],len(verify['tests']))
if __name__=='__main__':
    for word in sys.argv[1:]:verify(word)
