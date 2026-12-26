"""H-34. Keep the original data boundary. Verify preregistered tail hashes in preflight, pass only those hashes into the policy signature."""
from scope112 import *
import cutlist112,servicebank112 as b,servicerules112 as known
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/service-preflight'/digest(ENTRY)[:10]
FAIL=X/'checks/service-failure-9dc85ae2aaea'
PROOF=X/'checks/service-attempts-before.json'
GUARDS=[ENTRY,Path(cutlist112.__file__),known.HERE]
OLD_SEAL=b.seal_code
PUBLISH=b.paired_register
def failed():
    require(digest(PROOF)=='5e0deb5784fd49ed9c6718d723e6b671f2425dc55b1b68ec2a8152d1339dba77','manifest')
    idx=read(PROOF);require(idx['source']==name(b.SERVICE)and idx['hashes']=={q.name:digest(q)for q in FAIL.iterdir()},'prior changed')
    return read(FAIL/'registration.json')
def narrow(worker,role,paths,hashes):
    require(worker==X/'fresh-service'and role in ('A','B') and paths==b.tail_inputs(),'worker identity')
    require(paths==[known.TAIL/'settings.json',known.TAIL/'verified.json'],'only two')
    for f in paths+[b.SKILL_MAPS]:require(hashes.get(name(f))==known.REG[f],'source '+name(f))
    require(hashes.get(name(Path(b.__file__)))==known.PIN[Path(b.__file__)],'code')
    return {name(p):hashes[name(p)]for p in paths}
def worker_code(prechecked,arm):
    bound=narrow(b.SERVICE,arm,b.tail_inputs(),prechecked)
    def code(files):
        require(files is b.SKILL_CODE and set(prechecked)=={name(f)for f in files},'scope')
        actual=OLD_SEAL([f for f in files if name(f)not in bound])
        require(not(set(actual)&set(bound))and actual|bound==prechecked,'unverified')
        return actual|bound
    return code
def pin():
    old=failed()
    require(digest(Path(b.__file__))==known.PIN[Path(b.__file__)]and
        old['source']==OLD_SEAL(b.SKILL_CODE),'before and after')
    require(read(known.TAIL/'verified.json')==dict(settings=known.REG[known.TAIL/'settings.json'],
          registration=digest(known.TAIL/'registration.json')),'tail proof')
    for p in (known.TAIL/'registration.json',):require(digest(p)==known.PIN[p],'tail contract')
    return old
def dry():
    before=pin();src=before['source'];bound=narrow(b.SERVICE,'A',b.tail_inputs(),src)
    paths=b.tail_inputs()
    denied=[]
    def expect(label,f):
        try:f()
        except ValueError:denied.append(label);return
        raise ValueError('accepted '+label)
    real=b.SERVICE
    expect('arm',lambda:narrow(real,'hist',paths,src))
    expect('consumer',lambda:narrow(real/'A','A',paths,src))
    expect('path',lambda:narrow(real,'A',paths[::-1],src))
    expect('extra',lambda:narrow(real,'A',paths+[b.SKILL_MAPS],src))
    for k in [*bound,name(b.SKILL_MAPS),name(Path(b.__file__))]:
        expect('different '+k,lambda:narrow(real,'A',paths,src|{k:'0'*64}))
        expect('omitted '+k,lambda:narrow(real,'B',paths,{p:v for p,v in src.items()if p!=k}))
    require(len(denied)==12,'refused')
    for arm in 'AB':
        code=worker_code(src,arm)
        require(code(b.SKILL_CODE)==src,'signature changed')
        expect('copy '+arm,lambda:code(list(b.SKILL_CODE)))
    q=dict(actor=before['spec']['teacher']['weights'],maps=before['spec']['maps'],seed=95002,source=src)
    return dict(previous=digest(FAIL/'registration.json'),original_policy=sha(pack(q)),bound=bound,refused=denied,
                before=digest(PROOF),programs=OLD_SEAL(GUARDS))
def current():
    old=pin();reg=read(b.SERVICE/'registration.json')
    require(reg['source']==old['source']|OLD_SEAL(GUARDS) and reg['spec']==old['spec'],'unintended protocol change')
    return old['source']
def one(arm):
    prechecked=current()
    # execute_service first calls registered_spec, then installs its own unmodified positive file list.
    with patch.object(b,'seal_code',worker_code(prechecked,arm)):
        b.execute_service(arm)
def finish():
    source=current();test=read(BASE/'control.json')
    require(test==dry(),'evidence')
    v=read(b.SERVICE/'verified.json')
    for arm in 'AB':
        folder=b.SERVICE/arm
        info,proof=b.bundle(b.SERVICE,arm)
        actual=read(folder/'reads.json')
        require(v==proof and proof['registration']==digest(b.SERVICE/'registration.json')and
            info['policy']==test['original_policy'] and proof['detail']['counts']['maps']==1000 and
            not set(actual)&set(test['bound']) and name(b.SKILL_MAPS) in actual,'post verification')
        print(arm,proof['detail']['counts']['maps'],proof['detail']['sample']['accepted'])
    print(name(BASE),save(BASE/'verified.json',dict(report=digest(BASE/'control.json'),source=source,
          actor=test['original_policy'],verified=digest(b.SERVICE/'verified.json'),
          reads={arm:digest(b.SERVICE/arm/'reads.json')for arm in 'AB'})))
def run():
    require(dry()==read(BASE/'control.json'),'dry first')
    def extended(folder,spec,files):
        require(folder==b.SERVICE and files==b.SKILL_CODE,'producer')
        return PUBLISH(folder,spec,[*files,*GUARDS])
    with patch.object(b,'paired_register',extended):b.register_service()
    current()
    b.run_pair(ENTRY,b.SERVICE,['worker'])
    finish()
if __name__=='__main__':
    command=sys.argv[1]
    if command=='dry':
        print(name(BASE),save(BASE/'control.json',dry()))
    elif command=='run':run()
    elif command=='worker':one(sys.argv[2])
    elif command=='finish':finish()
    else:raise ValueError(command)
