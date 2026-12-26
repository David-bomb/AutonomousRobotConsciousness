"""Training side of H-09. Classify availability of a physically short finish independently of section titles."""
from scope112 import *
import collections,zlib
import lengths112 as motion
SCRIPT=Path(__file__);BASE=X/'checks/matched-skills'/digest(SCRIPT)[:10]
def source(kind,mode):
    if mode=='historical':
        p=X/'checks/matched'/kind/(digest(X/'matched112.py')[:10]+('-archive' if kind=='detour'else'-own'))
        assertable=read(p/'verified.json')
        require(assertable['registration']==digest(p/'registration.json')and assertable['report']==digest(p/'report.json') and
                read(p/'report.json')['bank']==digest(p/'bank.z'),'historic bank')
        return p,json.loads(zlib.decompress((p/'bank.z').read_bytes()))['rows']
    require(mode=='new','unknown mode')
    p=X/'matched'/(kind+'-bank');e=read(p/'verified.json')
    a,b=[(p/s/'data.z').read_bytes() for s in 'AB']
    require(e['registration']==digest(p/'registration.json') and e['encoded']==sha(a) and a==b,'current bank')
    buf=zlib.decompress(a)
    require(sha(buf)==e['raw'] and e['detail']['training_support'],'payload')
    return p,json.loads(buf)['rows']
def run(kind,mode):
    require(kind in ('long','detour','service'),'family')
    p,rows=source(kind,mode);folder=BASE/mode/kind
    entered=save(folder/'registration.json',dict(script=digest(SCRIPT),physics=digest(Path(motion.__file__)),read=digest(p/'verified.json'),
        path=name(p),mode=mode,kind=kind,rule='If d <= min(fuel, 2 * health), no service needed. Otherwise distinguish equal vs longer feasible distance.'))
    counter=collections.Counter();gaps=collections.Counter();table=[]
    for arm,ls in rows.items():
        by=collections.Counter()
        for r in ls:
            a=motion.Arena(r)
            d=a.distance();h=a.least(d)
            require((d,h)==(r['shortest'],r['feasible_length']) and 0<d<=h<=a.limit,'shortest mismatch')
            budget=min(a.fuel,2*a.health)
            label='optional' if d<=budget else 'on_path' if h==d else 'detour'
            require(label!='optional' or h==d,'resource constraint')
            by[label]+=1;gaps[str(h-d)]+=1
            table.append(dict(task=r['task_id'],row=motion.geometry(r),arm=arm,geometry=d,feasible=h,unserved=budget,skill=label))
        counter[arm]=dict(by)
    result=dict(registration=entered,assignments=save(folder/'assignments.json',table),n=len(table),
        tasks=len({r['task']for r in table}),gaps=gaps,by_pool=dict(counter))
    save(folder/'verified.json',result)
    print(name(folder),len(table),dict(counter),flush=True)
if __name__=='__main__':
    for argument in sys.argv[2:]:run(argument,sys.argv[1])
