"""M-29. Preserve recorded reads and separately prove pre-hook identity of paired matched courses."""
from scope112 import *
import collections
from unittest.mock import patch
import readproof112 as proof,access112 as paths,lineage112 as lineage
HERE=Path(__file__)
OUT=X/'checks/read-boundaries'/digest(HERE)[:10]
PIN={'bridge112.py':'93ba49d3da6ff1af63f9d619e8b2afeab8e43c5e53bed7a299b858fe585dccea',
     'drive_matched112.py':'25778674fdcc339192a4f6a0cb26f3d49681924799dcd01d02e4a502e44fd805',
     'onward112.py':'695b41d01412402a3a36c8ca9a0f11e708f46365a87b32bfc8a0c43b97707ea2',
     'safeexec112.py':'45ad6d9b0e909ed2fcc56da9985e2429ec257ee7f84aebd23b55ceb8f8c57f53'}
PROOF='bf1a3a200c1f596e93b571ad2ac36455d5f0d646197815dc232ab45465229589'
CAPTURE=paths.captures
KINDS={'matched/long','matched/detour','matched/service'}
LOG='read-set.json'
def check_delta(root,lr,reg,reports):
    require(root in {X/k for k in KINDS},'not a matched course')
    own=name(root/'registration.json')
    require(all(d['registration']==reg for d in reports)and len(reports)==2,'missing or stale start')
    norm={};seen={}
    for s in 'AB':
        logs=lr[s];require(set(logs)=={LOG}and sorted(set(logs[LOG]))==logs[LOG],'incomplete stream')
        seq=logs[LOG];norm[s]=collections.Counter()
        for p in seq:
            cat,owner=proof.decode(p,s,{})
            if cat=='sync':continue # lineage.inspect checks both receipt bodies.
            norm[s][paths.normal(p,s)]+=1
        seen[s]=own in seq
    require(seen==dict(A=False,B=True),'unexpected pre-hook asymmetry')
    require(norm['A']+collections.Counter([own])==norm['B'],'other inputs unequal')
    return seen
def match(root):
    key=root.relative_to(X).as_posix()
    plan=read(root/'registration.json')
    h=digest(root/'registration.json')
    require(key in KINDS and plan['spec']['kind']==root.name,'scope')
    for k,w in PIN.items():require(digest(X/k)==w==plan['source'][name(X/k)],'source drift '+k)
    raw={s:CAPTURE(root/s)for s in 'AB'}
    reports=[read(root/s/'done.json')for s in 'AB']
    seen=check_delta(root,raw,h,reports)
    require(reports[0]==reports[1]==read(root/'verified.json'),'publication')
    stages={};spec=plan['spec']
    require(set(spec['schedules'])==set(reports[0]['outputs']),'variants')
    for k,seq in reports[0]['outputs'].items():
        require(len(seq)==len(spec['schedules'][k])>1,'number of cuts')
        for r,cfg in zip(seq,spec['schedules'][k],strict=True):
            stage=r['stage']
            proof.canonical(stage)
            require(stage==k+'-'+str(cfg['budget'])and stage not in stages and '/'not in stage,'stage identity')
            ca,cb=[read(root/s/stage/'contract.json')for s in 'AB']
            ra,rb=[read(root/'sync'/s/(stage+'.json'))for s in 'AB']
            require(ca==cb and ca['registration']==h and ca['branch']==stage and ca['budget']==cfg['budget'],'contract')
            require(ra==rb and ra['key']==r['key'],'receipt')
            stages[stage]=dict(contract=sha(pack(ca)),receipt=sha(pack(ra)))
    tests={}
    for bad in ('no B receipt','extra registration','foreign data','changed side','other registration','unrelated course','prior seal'):
        inputs={s:{LOG:raw[s][LOG][:]}for s in 'AB'};items=inputs['B'][LOG]
        trial=[r.copy()for r in reports];p=root
        if bad=='no B receipt':items.remove(name(root/'registration.json'))
        if bad=='extra registration':items.append(name(X/'extra-coverage/registration.json'))
        if bad=='foreign data':items.append(name(X/'early/A/net.pt'))
        if bad=='changed side':trial[1]['registration']='0'*64
        if bad=='other registration':items.remove(name(root/'registration.json'));items.append(name(X/'early/registration.json'))
        if bad=='unrelated course':p=X/'supply/peak'
        if bad=='prior seal':items.append(name(X/'archive-v1/seal.json'))
        items.sort()
        try:check_delta(p,inputs,h,trial)
        except ValueError as e:tests[bad]=str(e)
        else:raise ValueError('unsafe exception '+bad)
    with patch.object(paths,'captures',CAPTURE),patch.object(lineage,'approved',proof.approved),patch.object(lineage,'decode',proof.decode):
        try:lineage.inspect(key,False)
        except ValueError as e:
            require(str(e)=='not paired '+key,'other failure')
            original=str(e)
        else:raise ValueError('no original refusal')
    return dict(registration=h,confirmed_before_hook=['A','B'],in_post_hook=seen,post_hook={s:dict(files=len(raw[s][LOG]),sha=digest(root/s/LOG))for s in 'AB'},
        stages=stages,refusal=original,negative=tests,limits='Both calls enter registered_spec before own_input. B additionally restores after cut one through fetch and contract_of, recording the hash in the observed window. Sets do not count re-reads.')
def run(words):
    require(digest(X/'readproof112.py')==PROOF,'validator drift')
    done={}
    def first(p):
        observed=CAPTURE(p)
        k=p.parent.relative_to(X).as_posix()
        if k not in KINDS:return observed
        if k not in done:done[k]=match(p.parent)
        require(digest(p/LOG)==done[k]['post_hook'][p.name]['sha'],'capture drift')
        # Do not fabricate an A read. Both preregistrations are measured separately.
        own=name(p.parent/'registration.json')
        return {LOG:[v for v in observed[LOG]if v!=own]}
    with patch.object(paths,'captures',first),patch.object(proof,'WHERE',OUT),patch.object(proof,'HERE',HERE):
        proof.main(words)
    report=dict(proof=PROOF,subjects=words,boundaries=done,code=PIN,comparison='Recorded post-hook inputs excluding self-registration on these three matched courses only. Raw sets and preregistrations reported separately.')
    dst=OUT/('confirmed-'+sha(pack(report))[:12]+'.json')
    save(dst,report);print(name(dst),[(k,len(v['stages']))for k,v in done.items()])
if __name__=='__main__':run(sys.argv[1:])
