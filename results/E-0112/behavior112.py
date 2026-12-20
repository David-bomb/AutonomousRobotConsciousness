"""M-11 and M-02. Dev behavior from saved commands only, including public-input cycles."""
from scope112 import *
import loops112 as loop,classes112 as services,devproof112 as validator,classroom112 as cohort
import collections
HERE=Path(__file__);BASE=X/'checks/service-behavior'/digest(HERE)[:10]
EARLY={'W28':('cross/W1','W1-8192'),'A26':('cross/A11','A11-24576'),
    'R34':('online/A11','grpo-g4-own-achieved-more-s95002-achieved-elite-transfer-65536'),
    'R28':('online/W1','grpo-g4-elite-warm-s95002-elite-transfer-65536'),
    'X23':('preparations/goal-count-all-extra','goal-count-all-extra-16384')}
LATE='R39 L38 R40 D43 R43 W44 R44 W45 R45 T46 R46 A47 R47 S47 R48 W48 N49 RN49 U46 E50 M1'.split()
PARENTS=dict(W28='D25',A26='W28',R28='W28',R34='A26',S37='R34',H29='R34',H33='H29',
   prior='R34',chosen='R34',X23='W28',X32='X23',S38='S37',**{'prior-online':'prior','chosen-online':'chosen'})
PARENTS.update({k:v['parent'] for k,v in read(X/'dependencies.json')['main'].items()if k in LATE})
SLICES=dict(students=['D25','W28','A26','R28','R34','S37','H29','H33','prior','chosen','prior-online','chosen-online'],
    alternative=['X23','X32'],side=['S38'],late=LATE)
def observed(k):
    if k=='D25':home='head';tag=validator.HEAD
    elif k in EARLY:home,tag=EARLY[k]
    elif k in LATE:home='late/'+k;tag=''
    else:
        f=cohort.OUT/(k+'.json');v=read(f)
        require(v['script']==digest(Path(cohort.__file__)) and v['validator']==digest(Path(validator.__file__)),'reader')
        home='providers/goal-count-all-extra'if k=='X32'else'students/'+k;tag=v['tag']
        require(v['source']==digest(X/home/'verified.json'),'certificate')
    root=X/home;doc=read(root/'verified.json');require(doc['registration']==digest(root/'registration.json'),'signature')
    pair=[]
    for arm in 'AB':
        p=root/arm/tag/'dev.json'
        if k in LATE:
            sig=doc['dev'];require(sig==read(root/'sync'/arm/'score.json'),'score sign')
            require(doc['proof']['weights']==sig['weights'] and doc==read(root/arm/'done.json'),'model')
        else:
            sig=read(root/'sync'/arm/(tag+'-dev.json'))
            require(sig['weights']==read(root/'sync'/arm/(tag+'.json'))['weights'],'tensor link')
        require(digest(p)==sig['tape'],'full dev output');pair.append(sig)
    require(pair[0]==pair[1],'paired')
    return home,tag,sig,read(p)
def compare(a,b):
    an=a['successful'];bn=b['successful']
    out=dict(kept=sorted(set(an)&set(bn)),added=sorted(set(bn)-set(an)),lost=sorted(set(an)-set(bn)))
    x={i['name']:i for i in a['traces']};y={i['name']:i for i in b['traces']}
    out.update(entered_cycle=sorted(t for t,u in x.items()if not u['period'] and y[t]['period']),
       escaped_cycle=sorted(t for t,u in x.items()if u['period'] and not y[t]['period']))
    return out
def one(k,maps,grid):
    home,tag,sig,rides=observed(k)
    cases=services.routes(rides);audit=[loop.trace(r,maps[r['name']]) for r in rides];summary=loop.describe(audit)
    require(len(audit)==100 and [summary[q]for q in ('successful','steps','bumps')]==[sig[q]for q in ('wins','steps','bumps')],'counts')
    for r in rides:
        g=grid[r['name']];validator.rules.audit(g,r,(g.direct,g.real))
    for group in cases['cases']:
        require(group['skill']==grid[group['map']].skill,'type')
    wins=sorted(r['name'] for r in rides if r['success'])
    record=dict(folder=home,source=digest(X/home/'verified.json'),h=digest(HERE),tag=tag,receipt=sig,stats=summary,traces=audit,
        classification=cases,successful=wins,detour=[t for t in wins if grid[t].skill=='detour'])
    parent=PARENTS.get(k)
    if parent:
        p=BASE/(parent+'.json');prev=read(p)
        require(prev['source']==digest(X/prev['folder']/'verified.json') and prev['h']==digest(HERE),'parent')
        record['vs']=dict(parent=parent,file=digest(p),**compare(prev,record))
    if k in ('H33','E50','M1'):
        alt={'H33':'S37','E50':'U46','M1':'U46'}[k]
        record['vs_partner']=dict(partner=alt,**compare(read(BASE/(alt+'.json')),record))
    sig=save(BASE/(k+'.json'),record)
    print(k,len(wins),len(record['detour']),summary['repeated'],summary['cycle_steps'],summary['steps'],flush=True)
    return sig
def main(which):
    loop.torch.set_num_threads(1)
    arena=validator.panel()
    maps={v['name']:v for v in loop.course.assess_rows('dev')}
    require(set(arena)==set(maps),'scope')
    rows={k:one(k,maps,arena)for k in SLICES[which]}
    save(BASE/(which+'-verified.json'),dict(script=digest(HERE),panel=digest(validator.OUT/'panel.json'),
       deps=[digest(Path(m.__file__)) for m in (loop,services,validator,cohort)],reports=rows,
       scope='Only the frozen dev action sequences. Identity at encoder level. No model selection, no new inference.'))
    print(name(BASE))
if __name__=='__main__':main(sys.argv[1])
