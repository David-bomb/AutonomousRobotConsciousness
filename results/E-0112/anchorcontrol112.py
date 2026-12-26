"""H-31. Two anchored GRPO lines with common teacher/student batch and the analytic first derivative.
A and B use their own fresh B12. No changes to the historical enrollment or the primary pair.
"""
from scope112 import *
import cutlist112
import anchorcopy112 as source,anchorstep112 as diagnosis,sources112 as s
import stream112,seedtrack112,safeexec112 as guards
from unittest.mock import patch
ENTRY=Path(__file__);CONTROL=diagnosis.ROOT/'verified.json';DEST=X/'checks/anchor-corrected'/digest(ENTRY)[:10]
def corrected(config,weights):
    kind=s.version(config)
    require(kind in s.BETAS and config['seed']==95002 and config['method']=='grpo','anchor method')
    context=s.globals_rng()
    net=s.Navigator().cuda();net.load_state_dict(weights);net.requires_grad_(False).eval();s.apply_rng(context)
    return diagnosis.matching(net,s.BETAS[kind],diagnosis.stable)
def registration():
    source.check('check')
    before=s.SIB/'registration.json';proof=read(CONTROL)
    require(proof['registration']==digest(CONTROL.parent/'registration.json')and proof['fp64']<1e-14,'short comparison')
    old=read(before)
    require(all(digest(D/n)==v for n,v in old['source'].items()),'source')
    book=old['spec'];active=[k for k in book['order'] if k in proof['runs']]
    require(len(active)==2 and all([c['budget'] for c in book['programs'][k]]==[65536,131072,262144] for k in active),'design')
    require(all(s.payload(DEST,arm)[-1]==book['basis'] for arm in 'AB'),'common input')
    archive=read(source.BASE/'manifest.json')
    for arm in 'AB':
        for p in s.inputs(DEST,arm):
            rel=name(p)
            if rel not in archive['files']:
                require(p.name=='complete.json' and 'sync' in p.parts,'unarchived '+rel)
                rel=name(p.parents[2]/arm/'done.json')
            require(digest(p)==archive['files'][rel]['sha256'],'unconfirmed '+rel)
    spec={k:book[k] for k in ('basis','choice','dev','inputs','selection','speed','fixed')}
    spec.update(order=active,programs={k:book['programs'][k] for k in active},stage='H-31',compared=digest(before),
        boundary='Single added treatment: common reference batch plus analytic first derivative. Controls are the protected signed A/B streams.',
        admissions='No choice by scores. Own 720 tasks for each recalibration. All recorded thresholds, full groups, identical seed, group and optimizer rule.',
        limits='This is an isolated source comparison, no automatic substitution of its results into the primary run.')
    checks=[ENTRY,source.HERE,source.BASE/'manifest.json',diagnosis.HERE,CONTROL,CONTROL.parent/'registration.json',before,Path(cutlist112.__file__)]
    with guards.install():s.paired_register(DEST,spec,[D/n for n in old['source']]+checks)
    print(name(DEST),digest(DEST/'registration.json'),active,flush=True)
def main(who):
    if who in ('run','register'):
        registration()
        if who=='run':guards.PAIR(ENTRY,DEST,[])
        return
    require(who in 'AB'and len(who)==1,'arm')
    with guards.install(),patch.object(stream112,'seed_policy',seedtrack112.seeded),patch.object(s,'fitter',corrected):
        s.work(DEST,who)
if __name__=='__main__':main(sys.argv[1])
