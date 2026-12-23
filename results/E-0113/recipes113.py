"""E-0113 B. Only the step rule changes. A remains immutable."""
import os
import sys
import scope113 as s
import session113 as st
import train113 as a
import register113 as initial
import score113 as scoring
import bounded113 as b
import stepcheck113 as tests

CORE=(*st.CORE,'bounded113','follow113','recipes113','stepcheck113','register113','compare113','score113',
      'boundconfirm113')
PRIOR=('4e92a99813fd6aac3280297611eea8a85f8b250ec0f4e54e0d6b4ed634094783',
       'a3a67f7e44791f1634b74362b685611c93a80cc7fc479047a8d4b369c7ef9b21')


def recipe(mode):
    cfg=a.protocol(mode)
    cfg.update(step_rule='B',threshold=b.LIMIT,oversize_updates=b.STEPS,
               length='A for at most 512 useful transitions, otherwise equal time draws with replacement per ride',
               samples='k=floor(256/active rides) each update, fresh draws stored via shuffle RNG')
    return cfg


def attach(proof):
    h=st.key(tests.signature())
    target=s.HERE/'checks'/('bounded-'+h[:14])
    s.check(s.digest(target/'registration.json')==h and s.digest(target/'verified.json')==proof,'B controls')
    item=s.read(target/'verified.json')
    s.check(item['reg']==h and item['profile']==initial.inspected(PRIOR) and
            item['gradient']['max_gap']<1e-12 and item['indices']['active']==8 and
            item['boundaries']['sampled']['processed']==544,'B control result')
    return dict(reg=h,proof=proof)


def check_probe(gate,proof):
    left,right='cap-probe-a','cap-probe-b'
    f=s.HERE/'confirm'/(left+'--'+right+'.json')
    s.check(s.digest(f)==gate,'probe receipt')
    check=s.read(f)
    s.check(check['mode']=='probe' and check['left']==left and check['right']==right and
            check['code']==s.sources('compare113','boundconfirm113') and
            check['restart']['before']>0 and check['restart']['after']>=0 and
            check['restart']['mid']==s.digest(s.HERE/'confirm'/(right+'-mid.json')) and
            check['playback']['rides']==3584 and len(check['blocks'])==7,'unconfirmed probe')
    for offset,item in enumerate((left,right)):
        home=st.directory(item)
        key,finish=check['inputs'][2*offset:2*offset+2]
        plan=validate(home,key)
        s.check(plan['purpose']=='probe' and plan['seed']==11301 and
                plan['bounded_checks']['proof']==proof and
                s.digest(home/'complete.json')==finish,'probe origin')
    return gate


def registration(label,kind,seed,proof,gate):
    plan=initial.protocol(label,kind,int(seed),*PRIOR)
    if kind=='probe':
        s.check(gate=='none','wrong probe input')
    else:
        check_probe(gate,proof)
    cfg=recipe(plan['recipe']['mode'])
    plan.update(trainer='bounded113',recipe=cfg,bounded_checks=attach(proof),probe_gate=gate,code=s.sources(*CORE),
                commitment=s.sources('recipes113','compare113','follow113','boundconfirm113'))
    if kind=='candidate':
        s.check(plan['assessment']==scoring.procedure(cfg),'score rule')
    return plan


def validate(run,reg):
    plan=st.verify_config(run,reg)
    s.check(plan['code']==s.sources(*CORE) and plan['trainer']=='bounded113'
            and plan['initial']=='random' and plan['recipe']==recipe(plan['recipe']['mode'])
            and plan['training_checks']==dict(registration=PRIOR[0],result=PRIOR[1])
            and plan['bounded_checks']['reg']==st.key(tests.signature()),'bound training code')
    return plan


if __name__=='__main__':
    s.install('report')
    label,kind,seed,proof,gate,mode=sys.argv[1:]
    p=st.directory(label)
    s.check(mode in ('preview','register') and not os.path.lexists(p)
            and not os.path.lexists(scoring.scores(p)),'prior B run')
    cfg=registration(label,kind,seed,proof,gate)
    key=st.key(cfg)
    if mode=='register':
        s.check(key==s.ticket(p/'registration.json',cfg) and validate(p,key)==cfg,'wrong ticket')
    print(label,key,cfg['budget'],flush=True)
