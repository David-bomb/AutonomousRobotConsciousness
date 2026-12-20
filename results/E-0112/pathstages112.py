"""H-04/H-16/M-02. Audit the same saved actions across parent and child on each ordered path.
No live policies, command substitutions or calls to the evaluation loop. U46 and W48 are siblings.
"""
from scope112 import *
import cutlist112
import interventions112 as m
import detourtime112 as checks
from collections import Counter
ENTRY=Path(__file__);BASE=X/'checks/service-by-source'/digest(ENTRY)[:10]
def changed(a,b):
    if a==b:return None
    f=next((i+1 for i,(l,r)in enumerate(zip(a,b))if l!=r),None)
    require(f is not None,'terminal prefix mismatch')
    return f
def search(z):
    require(z.isdigit()and str(int(z))==z and 0<=int(z)<=9,'case')
    m.a.j.cpu_only()
    with m.a.ro.no_training():
        book=m.source(z);dirs=book['stages']
        master=checks.MAIN/'registration.json';spec=read(master)['spec']['plan'][int(z)]
        require(spec['case']==int(z) and spec['live']==checks.SOURCES[:int(z)] and
            m.a.j.PREV['U46']=='R48'and m.a.j.PREV['E50']=='RN49','scheme')
        groups=m.a.work.arena();labels={n:g.skill for n,g in groups.items()}
        require(Counter(labels.values())=={'optional':15,'detour':8,'on_path':77},'classes')
        _,trips,ref=m.a.primary('R39')
        require(ref==book['initial'],'start')
        rows={'R39':{r['name']:r for r in trips}};releases={'R39':ref}
        for k in m.ORDER:
            t,rows[k]=m.stack(z,k);releases[k]=t['points'][-1]['receipt']
            require(t['parent']==releases[m.a.j.PREV[k]]['key'] and
                rows[k].keys()==groups.keys()==rows['R39'].keys(),'lineage')
            skill=Counter(labels[n]for n,r in rows[k].items()if r['success'])
            require(all(skill[c]==t['by_class'].get(c+'/success',0)for c in set(labels.values())),'group alignment')
        output={};effects={}
        for k in m.ORDER:
            p=m.a.j.PREV[k];a,b=rows[p],rows[k]
            shifts={n:changed(a[n]['commands'],b[n]['commands'])for n in a}
            for n,x in shifts.items():
                if x is None:
                    require(all(a[n][f]==b[n][f]for f in ('status','steps','actual_return','services','bumps','refuels','repairs')),'same commands')
            diff={'gained':sorted(n for n in a if b[n]['success']and not a[n]['success']),
                  'lost':sorted(n for n in a if a[n]['success']and not b[n]['success'])}
            effects[k]=dict(parent=p,wins=sum(r['success']for r in b.values()),same=sum(i is None for i in shifts.values()),
                first=sum(i==1 for i in shifts.values()),later=sum(i is not None and i>1 for i in shifts.values()),
                affected={n:i for n,i in shifts.items()if i is not None},**diff)
            for n in sorted(groups):
                if labels[n]!='detour':continue
                l=b[n];seen,_=checks.service.inspect(l,groups[n])
                output.setdefault(n,{})[k]=dict(parent=p,first=shifts[n],steps=l['steps'],success=l['success'],status=l['status'],
                    refuels=l['refuels'],repairs=l['repairs'],category=seen['category'],command_hash=sha(l['commands'].encode()))
        successful={k:sorted(n for n,v in output.items()if v[k]['success'])for k in m.ORDER}
        compare={n:dict(first=changed(rows['U46'][n]['commands'],rows['M1'][n]['commands']),
            RN49=rows['RN49'][n]['success'],U46=rows['U46'][n]['success'],E50=rows['E50'][n]['success'],M1=rows['M1'][n]['success'])
            for n in output}
        result=dict(sha256=digest(ENTRY),declaration=digest(master),trial=spec,source=digest(m.a.BASE/(z+'.json')),
            register=digest(m.ENTRY),library=digest(checks.ENTRY),stages=m.ORDER,states=releases,
            effects=effects,detours=output,wins=successful,transfer=compare)
        print(z,name(BASE),save(BASE/(z+'.json'),result),[(k,effects[k]['first'],effects[k]['later'],successful[k])for k in ('R48','W48','U46','RN49','E50','M1')],flush=True)

def complete():
    proof=m.BASE/'matched.json';comparison=read(proof)
    detail=checks.BASE/'complete.json';paths=read(detail)
    require(paths['inputs'][name(proof)]==digest(proof),'joint evidence')
    receipts={};seen=set();tails={};swaps={}
    for i,rec in enumerate(comparison['summary']):
        key=str(i);p=BASE/(key+'.json');x=read(p)
        require(rec['n']==i and x['trial']['live']==rec['live'] and x['sha256']==digest(ENTRY)and
            x['source']==comparison['inputs'][name(m.a.BASE/(key+'.json'))] and
            x['effects']['M1']['wins']==rec['wins'],'wrong arm')
        receipts[key]=digest(p)
        seen.update((k,v['key'])for k,v in x['states'].items())
        level=x['wins']
        for n,v in x['detours'].items():
            require(v['M1']['command_hash']==paths['maps'][n]['outcomes'][key]['commands'],'M1 tape disagreement')
        tails[key]=dict(last={k:level[k]for k in 'R48 W48 N49 RN49 U46 E50 M1'.split()},
            final=x['effects']['M1'],start=x['effects']['E50'],wake=x['effects']['W48'])
        if i:
            title=checks.SOURCES[i-1]
            swaps[title]={k:{'gained':sorted(set(level[k])-set(prev[k])),
                          'lost':sorted(set(prev[k])-set(level[k]))}for k in m.ORDER if level[k]!=prev[k]}
        prev=level
    require(len(receipts)==10,'missing arms')
    print(name(BASE),save(BASE/'verified.json',dict(driver=digest(ENTRY),matched=digest(proof),deadlines=digest(detail),
        records=receipts,unique=len(seen),cases=tails,switches=swaps,
        interpretation='Branches share parents. Count distinct inputs separately from stage placements. No model selection or independent-seed inference.')),
        len(seen),[(k,v['wake']['first'],v['start']['later'],v['final']['same'])for k,v in tails.items()],flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:
        if job=='summary':complete()
        else:search(job)
