"""H-26. Remove both suffix arms at intake. Hold all independent and downstream proposals fixed."""
import scope112
from excluded112 import *
import excluded112 as omissions
import quota112 as probe
import collections
ME=Path(__file__)
CASE=X/'checks/suffix-exclusion'/digest(ME)[:10]
OLD=CASE/'archive'
NEW=CASE/'live'
NAMES=sorted(refresh112.series('suffix'))
REG=[*FINAL_CODE,ME,Path(review.__file__),Path(omissions.__file__),X/'resolved.json',Path(probe.__file__),probe.TEST/'verified.json']
def confirmed():
    require(len(NAMES)==2 and set(NAMES)<=set(boundaries())and not set(NAMES)&set(boundaries2()),'read limits')
    require(all(boundaries()[title]==524288 for title in NAMES),'last consumed threshold')
    require(read(probe.TEST/'verified.json')['registration']==digest(probe.TEST/'registration.json'),'strict gate')
def old():
    cpu_only();confirmed()
    prior=read(FIRST_STOCK)
    home=E9_ROOT/'native/hist'
    original=read(home/'pool.json')['best']
    require(digest(home/'pool.json')==read(home/'result.json')['pool']==read(stock_proof())['original_771'],'historical winners')
    student=X/'checks/students/S38'/(digest(X/'apprentice112.py')[:10]+'.json')
    parents=read(student)['parents']
    require(read(stock_proof())['student']==digest(student) and len(parents)==82 and sum(parents.values())==49152,'exposures')
    sig=pin(OLD,dict(rule='omit both at intake. Fixed teacher, panels, supplemental proposals; no retraining.',
            branches=NAMES,prior=digest(FIRST_STOCK),bank=digest(home/'pool.json'),s38=digest(student)),REG+[stock_proof(),student])
    first,info,skipped=without(points(boundaries(),True),'hist',NAMES,prior)
    require(first['prefixes']==prior['prefixes'],'prefix bounds')
    delta1=differences(prior['best'],first['best'],NAMES)
    reference=legacy_source_ids()['cut']
    env=native_input(read(CASES)['native'])
    expected={a:{k:p[k] for k in ('commands','groups','prefix')} for a,p in reference.items()}
    revised,_,recheck=stock112.combine(points(boundaries2(),True),'hist',env,first,mission_files(),extra_legacy(),expected)
    delta2=differences(original,revised['best'],NAMES)
    selected={k:parents[k] for k in delta2['before'] if k in parents}
    touched=set(delta2['delta']['gone']+delta2['delta']['changed'])
    details=dict(winners=len(delta2['before']),in_sample=selected,reads=sum(selected.values()),
            different=len(touched),different_and_read={i:v for i,v in selected.items()if i in touched})
    save(OLD/'verified.json',dict(registration=sig,early=delta1,final=delta2,skipped=skipped,initial=info,more=recheck,impact=details))
    print(name(OLD),details)
def register():
    confirmed()
    require(digest(OLD/'registration.json')==read(OLD/'verified.json')['registration'],'historical control')
    root=refresh112.FEED/'suffix'
    reg=read(root/'registration.json')['spec']
    require(read(root/'verified.json')['registration']==digest(root/'registration.json') and
       reg['diagnostic'] and not reg['original_quota_eligible'] and sorted(reg['order'])==NAMES,'wrong branch')
    first=points(boundaries(),False);more=points(boundaries2(),False)
    require(first==read(REFRESH/'registration.json')['spec']['sources']and more==read(ADMIT/'registration.json')['spec']['plus'],'cuts')
    regs={name(p):read(p/'verified.json')['raw'] for p in set(BANKS+FINAL+[PACKED,EXPAND,REPEAT,INVENTORY])}
    paired_register(NEW,dict(method='remove both suffix arms at intake. Keep all other proposals fixed. No search on newly unreached maps.',
            removed=NAMES,pre=first,more=more,evidence=digest(root/'verified.json'),parents=regs,
            prior=read(PAIRS/'first/verified.json')['result']),[*REG,OLD/'verified.json',root/'verified.json'])
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='archive':old()
    elif mode=='run':register();run_pair(ME,NEW,[])
    else:
        require(mode in ('A','B'),'arm')
        with patch.object(omissions,'AFFECT',NEW):omissions.fresh(mode)
