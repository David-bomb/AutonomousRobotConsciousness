"""H-01. Size and distance policy disentangled on B07 with B06 held fixed. No downstream usage."""
import owncourse112 as oc
from owncourse112 import *
import copy
from unittest.mock import patch
def area():return X/'checks/course-size'/digest(Path(__file__))[:10]
def run():
    reg,m,st,pools,api=common()
    seed=101972;ref=read(home()/'verified.json')
    require(ref['registration']==reg,'same B06')
    small,large=pools['self'],pools['teacher']
    require(len(small[0])==len(small[1])==100 and len(large[0])==len(large[1])==200,'levels')
    require(large[1][:100]==small[1] and large[2][:len(small[2])]==small[2],'identical native and service prefixes')
    p=dict(own100=small,teacher200=large,own200=[small[0]+large[0][100:],*large[1:]],teacher100=[large[0][:100],*small[1:]])
    diffs=[i for i in range(100) if course.navigation_task(p['own100'][0][i])!=course.navigation_task(p['teacher100'][0][i])]
    require(diffs and all(len(p[a][0])==len(p[a][1]) for a in p),'distance changes')
    key=pin(area(),dict(source=reg,parent=receipt(m),quota=4000,seed=seed,group=4,pools={k:fingerprint(v) for k,v in p.items()},
            distances=diffs,plan='B07 matched 2x2. Native and service by prefix. First 100 distances from teacher or self. Last 100 identical. No dev selection.'),
            [Path(__file__),Path(oc.__file__),home()/'registration.json',home()/'verified.json',tracked()/'B07.json',A/'seal.json'])
    results={name:ref['outputs'][k] for name,k in [('teacher200','teacher'),('own100','self')]}
    require(all(v['data']==fingerprint(p[k]) for k,v in results.items()),'crossed controls')
    for k in ('teacher100','own200'):
        with patch.object(oc,'home',area):
            rows,ending,retries=oc.repeat(key,m,copy.deepcopy(st),p,api,k)
        s=true_stats(rows)
        require(s['episodes']==4000 and s['commands']==ending['commands']-st['counters']['commands'],'quota')
        results[k]=dict(data=fingerprint(p[k]),assignments=list(map(len,p[k])),outcomes=s,tape=sha(pack(rows)),
                       state=ending,steps=ending['updates']-st['counters']['updates'],retries=len(retries))
        print(k,s['commands'],s['wins'],result_delta(results[k]),flush=True)
    contrasts={}
    for x,y in [('teacher100','own100'),('teacher200','own200'),('teacher100','teacher200'),('own100','own200')]:
        u,v=result_delta(results[x]),result_delta(results[y])
        contrasts[x+'-to-'+y]={k:v[k]-u[k] for k in u}
    save(area()/'verified.json',dict(registration=key,runs=results,contrasts=contrasts,distances=len(diffs)))
    print('contrasts',contrasts,flush=True)
def result_delta(d):
    return dict(steps=d['steps'],**{k:d['outcomes'][k] for k in ('wins','commands','varied','bumps')})
if __name__=='__main__':run()
