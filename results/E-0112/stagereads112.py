"""M-30. Restricted late-stage reading ledger. No new exception for an entire directory.
Keep M-29 and M-22 checks, add separately verified training tasks, constraints and late configuration.
"""
from scope112 import *
from unittest.mock import patch
import collections
import servicerules112 as svc,boundaryreads112 as br,premises112 as pre
import readproof112 as proof,lineage112 as line,access112 as raw
HERE=Path(__file__);OUT=X/'checks/late-access'/digest(HERE)[:10]
BIND={name(p):h for p,h in svc.REG.items()}
NATIVE=name(svc.BANK)
ALLOWED={name(svc.SIDE/'eligibility.json'):{'side','native-direct'},NATIVE:{'fresh-service','late/U46'}}
for p in (svc.TAIL/'settings.json',svc.TAIL/'verified.json'):
    ALLOWED[name(p)]={'late/'+s for s in 'T46 R46 A47 R47 S47 R48 W48 N49 RN49 E50 M1'.split()}
ORIGINAL=proof.decode;CLASS=pre.classify
def checked(worker,p,side,old):
    if p not in BIND:return ORIGINAL(p,side,old)
    require(not old and worker in ALLOWED[p] and side in ('A','B'),'consumer mismatch')
    return ('service-training'if p==NATIVE else 'training-rule',p)
def declared(k):
    if k in BIND:return 'training-bank'if k==NATIVE else 'training-rule'
    return CLASS(k)
def tests():
    require(digest(Path(svc.__file__))=='662b09d2b2a783e5a3b344bf3a767a748bca99d1d2075cb8f2538d68b46d6c63' and
       digest(svc.OUT/'verified.json')=='30cd0982abba8bd15a1f552ce99105735b081625334f070af094cc3b6be1cccd','physics evidence')
    v=read(svc.OUT/'verified.json')
    require(svc.check()==v['source']and v['records']==digest(svc.OUT/'maps.json')and set(ALLOWED)==set(BIND),'source')
    require(digest(Path(pre.__file__))=='183dea10bff28a6393f2fd69bec4d80a83b0e3b95747de6e6755f1129cf92b8d','prerequisites')
    proof.evidence();prior=proof.matrix()
    rejects={};replaced={}
    for p,owners in ALLOWED.items():
        for arm in 'AB':
            try:ORIGINAL(p,arm,{})
            except ValueError as e:replaced[arm+' '+p]=str(e)
            else:raise ValueError('earlier refusal not reproduced')
            for worker in sorted(owners):
                require(checked(worker,p,arm,{})[0]==('service-training'if p==NATIVE else 'training-rule'),'input category')
            for i,(w,b)in enumerate([('early',p),('students/S38',p),(min(owners),p.upper()),
                  (min(owners),p+'/../'+Path(p).name),(min(owners),p+'.old'),(min(owners),p.rsplit('/',1)[0]+'/weights.pt'),
                  (min(owners),p.rsplit('/',1)[0]+'/alternate.json'),(min(owners),name(X/'archive-v1/state.pt'))]):
                try:checked(w,b,arm,{})
                except ValueError as e:rejects[(arm+' '+p)+' '+str(i)]=str(e)
                else:raise ValueError('extra path accepted '+b)
    return save(OUT/'control.json',dict(code=digest(HERE),retained=prior,training=digest(svc.OUT/'verified.json'),
              exceptions=BIND,allowed={p:sorted(v)for p,v in ALLOWED.items()},earlier=replaced,rejected=rejects,
              base={name(Path(m.__file__)):digest(Path(m.__file__))for m in (pre,br,proof,line,raw,svc)}))
def run(k):
    c=tests()
    print(name(OUT),len(BIND),'precisely pinned files',len(read(OUT/'control.json')['rejected']),'rejected variants',flush=True)
    if k=='check':return
    proof.approved(k)
    readers=collections.defaultdict(set);seen=collections.defaultdict(set)
    inspect=line.inspect
    active=[]
    def observation(worker,partial):
        active.append(worker)
        try:return inspect(worker,partial)
        finally:active.pop()
    def measured(p,s,old):
        w=active[-1] if active else 'trap'
        v=checked(w,p,s,old)
        if p in BIND:readers[w,p].add(s)
        seen[w,p,s].add(v)
        return v
    def audit(words):
        # br.run retains the special proof for B's matched restoration. Reuse its graph format.
        with patch.multiple(line,OUT=OUT,HERE=br.HERE,approved=proof.approved,inspect=observation,decode=measured):
            line.collect(words)
    with patch.object(br,'OUT',OUT),patch.object(proof,'main',audit):
        br.run([k])
        with patch.multiple(pre,OUT=OUT/'registrations',classify=declared):
            pre.verify(k)
    require(all(v=={'A','B'}for v in readers.values()),'unpaired exceptional access')
    r=read(OUT/'registrations'/k/'verified.json')
    for (worker,p) in readers:
        require(worker in r['nodes'] and digest(D/p)==BIND[p],'wrong exception use')
        reg=read(X/worker/'registration.json')
        if p==name(svc.SIDE/'eligibility.json'):require(reg['spec']['cert']==BIND[p],'eligibility')
        else:require(reg['source'][p]==BIND[p],'registration '+p)
    if k in ('students/S38','late/M1'):
        require(any(p==name(svc.SIDE/'eligibility.json')for _,p in readers),'missing curriculum')
    if k=='late/M1':
        require({p for _,p in readers}==set(BIND)and {w for w,p in readers if p==NATIVE}==ALLOWED[NATIVE],'coverage')
    rec=dict(control=c,collector=digest(Path(br.__file__)),target=k,graph=r['graph'],binding=digest(OUT/'registrations'/k/'verified.json'),
        actual=dict((w+' '+p,sorted(z))for (w,p),z in readers.items()),paths=len(seen),
        ledger=sha(pack([(a,sorted(b))for a,b in sorted(seen.items())])),
        scope='Signatures and external reads from participating workers only. The four explicit exceptions require a separate corpus proof. Registered before and observed after installing the hook are distinct.')
    save(OUT/k/'verified.json',rec)
    print(k,len(seen),'distinct worker/path/arm',len(readers),'exception pairs',sorted({w for w,_ in readers}))
if __name__=='__main__':run(sys.argv[1])
