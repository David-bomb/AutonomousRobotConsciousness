"""H-02. Continuous control at exactly the interrupted 412-task initialization.
Recompute the full tape on CUDA from the D25 tensor parent with no state restore.
Compare against both committed transfers without loading their learner state.
"""
from scope112 import *
import providers112 as p, outagefit112 as backup,drawproof112 as ledger
HERE=Path(__file__);BASE=X/'checks/offline-continuous'/digest(HERE)[:10]
KEY='elite-size-573';JOB=X/'preparations'/KEY
def entry():
    before=backup.BASE/'four/before.json';after=backup.BASE/'four/after.json';seq=ledger.LOC/(KEY+'.json')
    cert=read(after);a=read(before);reg,s=p.registered_spec(JOB)
    require(a['budget']==512 and a['contracts_only']==[2048] and a['files']==cert['files'] and cert['budget']==8192,'interrupted segment')
    require(a['registration']==reg==cert['registration']==read(seq)['registration']and cert['verification']==digest(JOB/'verified.json'),'receipts')
    require(s['stage']==KEY and s['sites']==[128,512,2048,8192]and s['start']=='only tensors'and s['batch']==96,'initialization')
    manifest={}
    for f in sorted(JOB.rglob('*')):
        if f.is_file():
            key=f.relative_to(JOB).as_posix()
            h=save(BASE/'before'/key,f.read_bytes())
            require(h==digest(f),'copy');manifest[key]=h
    anchor=[]
    for arm in 'AB':
        m,st=p.anchor(KEY,arm)
        require(m==s['initial'],'D25');anchor.append(p.fingerprint(st))
    require(anchor[0]==anchor[1],'parent')
    proof=save(BASE/'before.json',dict(job=name(JOB),files=manifest,reg=reg,ancestor=anchor[0]))
    plan=dict(mode='local continuous control from own A D25, weight-only transfer. No optimization from a resumed checkpoint. No dev selection.',
        profile=s['device'],initial=s['initial'],seed=s['seed'],budgets=s['sites'],inputs=s['inputs'],rate=s['rate'],origin=proof,
        limits='exact CPU fingerprints, tape and first gradient equality at four budgets, exclude from downstream selection')
    return p.pin(BASE,plan,[HERE,before,after,seq,JOB/'registration.json',JOB/'verified.json',Path(backup.__file__),Path(ledger.__file__)]),s
def run():
    p.setup();spec,s=entry()
    m,st=p.anchor(KEY,'A');l=p.Fitting(st['net'],seed=s['seed'],rate=s['rate'])
    require(p.net_digest(l.net)==m['weights'] and not l.optim.state and not l.step,'random optimizer')
    data=p.prep_dataset(KEY,'A')
    require(s['inputs']=={name(home):p.bundle(home,'A')[1]['raw']for home in p.prep_bank(KEY)},'physical banks')
    answers={}
    for end in s['sites']:
        title=KEY+'-'+str(end);obs=[];probe={};start=p.fingerprint(l.state())
        hooks=p.first_updates(l,probe)
        while l.step<end:
            if l.step%128==0:p.require_strict(p.torch)
            obs.append(l.step_once(data))
            if len(obs)==1:
                for hook in hooks:hook.remove()
        state=l.state();p.verify_off(state);fp=p.fingerprint(state);raw=p.tape_text(obs)
        tape=save(BASE/(title+'.jsonl'),raw);parts={k:p.fingerprint(v) for k,v in state.items()}
        for arm in 'AB':
            link,ref,expect,info=p.fetch(JOB,arm,title,'updates',end)
            require(link['identity']['initial']==start and link['identity']['inputs']==data.items,'input')
            if raw!=expect:
                expected=[json.loads(line)for line in expect.splitlines()]
                first=next((i for i,(a,b)in enumerate(zip(obs,expected))if a!=b),None)
                save(BASE/'first-divergence.json',dict(tag=title,arm=arm,index=first))
                raise ValueError('unexpected continuous training tape')
            require(p.fingerprint(ref)==fp and link['parts']==parts and p.net_digest(l.net)==link['weights'],'endpoint')
            require(info['probe']==probe,'first step')
        answers[str(end)]=dict(initial=start,state=fp,parts=parts,weights=link['weights'],tape=tape,rows=len(obs),probe=probe)
        save(BASE/(title+'.json'),answers[str(end)])
        print(end,tape,fp,flush=True)
    require(all(digest(JOB/pth)==value==digest(BASE/'before'/pth)for pth,value in read(BASE/'before.json')['files'].items()),'source drift')
    save(BASE/'verified.json',dict(registration=spec,cuts=answers,steps=l.step,rows=l.draws))
    print(name(BASE),l.step,l.draws)
if __name__=='__main__':run()
