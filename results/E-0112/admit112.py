"""H-24 and H-25. Require an admissible, signed pair before collecting student updates.
The fixed path is always distinguished from the nomination. No automatic substitution.
"""
from scope112 import *
import gatepairs112 as gates,nominate112 as selection,graduate112 as driver
from unittest.mock import patch
ENTRY=Path(__file__)
LOC=X/'checks/pair-admission'/digest(ENTRY)[:10]
def validate(d,stage,proof,teacher,ref,live):
    require(d['historical']==(not live) and d['stage']==stage and d['checked']==960,'stage')
    require(d['script']==digest(Path(gates.__file__)) and d['sources']==gates.rules(),'rule version')
    require(d['teacher']==proof and d['result']==teacher and d['boundary']==ref,'unbound result')
    require(d['conditions']==gates.gate(stage,d['observed'])and d['qualified']and all(d['conditions'].values()),'training rule')
def nominate(p,panel,teacher,result):
    require(p['historical'] is False and p['code']==digest(Path(selection.__file__)) and
        p['upstream']==digest(selection.CODE) and p['panel']==panel and p['pair']==teacher and p['base']==result,'selection input')
    winner,rank=selection.choice(p['counts'])
    require(winner=='candidate1' and p['selected']==winner and p['as_registered'] and p['ranking']==[list(z)for z in rank],'different nomination')
def verify():
    folders=[gates.BASE/'boundaries.json']
    require(read(folders[0])==gates.test(),'historical checks')
    trials={}
    for s in ('first','second'):
        p=gates.BASE/'archive'/s/'verified.json';q=X/'historic-teachers'/s/'verified.json'
        f=read(p);v=read(q);b=digest(folders[0]);base=digest(q)
        validate(f,s,base,v['result'],b,False)
        faults=[]
        key='rescued_views' if s=='first'else 'alternate'
        for change in (dict(qualified=False),dict(historical=False),dict(checked=959),dict(script='x'),dict(teacher='x'),dict(result='x'),
                       dict(observed=dict(f['observed'],**{key:0})),dict(boundary='x')):
            try:validate(dict(f,**change),s,base,v['result'],b,False)
            except ValueError as ex:faults.append([next(iter(change)),str(ex)])
            else:raise ValueError('mutation accepted')
        trials[s]=dict(evidence=digest(p),faults=faults)
    reg=selection.BASE/'archive/verified.json';hyp=dict(read(reg),historical=False)
    accept=(hyp['panel'],hyp['pair'],hyp['base'])
    nominate(hyp,*accept)
    failed=[]
    for changed in (dict(as_registered=False),dict(selected='candidate2'),dict(panel='x'),dict(base='stale'),
                    dict(counts={**hyp['counts'],'candidate1':dict(hyp['counts']['candidate1'],other=0)})):
        try:nominate(dict(hyp,**changed),*accept)
        except ValueError as ex:failed.append([next(iter(changed)),str(ex)])
        else:raise ValueError('nomination mutation accepted')
    require(all(gates.course(k) in ('first','second')for k in driver.STAGES),'unknown consumer')
    save(LOC/'verified.json',dict(validator=digest(ENTRY),evidence=trials,ranking=digest(reg),rejections=failed,
           consumers=dict(sorted((k,gates.course(k)) for k in driver.STAGES))))
    print(name(LOC),len(failed)+sum(len(x['faults'])for x in trials.values()),'negative cases')
def authorized(k):
    stage=gates.course(k);require(stage in ('first','second') and k in driver.STAGES,'label')
    proof=LOC/'verified.json'
    require(read(proof)['consumers'][k]==stage and read(proof)['validator']==digest(ENTRY),'wrapper proof')
    election=gates.BASE/'live'/stage/'verified.json';q=X/'teachers'/stage/'verified.json'
    results=read(q);d=read(election)
    require(results['registration']==digest(q.parent/'registration.json'),'pair registration')
    validate(d,stage,digest(q),results['result'],digest(gates.BASE/'boundaries.json'),True)
    require(all(digest(D/rel)==h for rel,h in d['reference'].items()),'historic evidence')
    inputs=[ENTRY,proof,election,gates.BASE/'boundaries.json',Path(gates.__file__),Path(selection.__file__),
                  *[F/(key+'.py')for key in gates.FILES],*[D/k for k in d['reference']]]
    if stage=='second':
        source=selection.BASE/'live/verified.json';v=read(source)
        nominate(v,digest(X/'policies/verified.json'),digest(q),digest(election))
        inputs.extend((source,selection.CODE))
    return inputs
def run(k,side,flag):
    approved=authorized(k)
    with patch.object(driver,'ENTRY',ENTRY),patch.object(driver,'CODE',driver.CODE+approved):
        if side!='run':
            reg=read(driver.student.LEARN/k/'registration.json')
            require(all(reg['source'][name(p)]==digest(p) for p in approved),'training pin')
        driver.run(k,side,flag)
if __name__=='__main__':
    if sys.argv[1]=='check':verify()
    else:
        for label in sys.argv[1].split(','):run(label,sys.argv[-1],'direct' in sys.argv[2:])
