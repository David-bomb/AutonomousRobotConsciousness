"""M-11. Reconstruct only stored commands. Compare full encoded inputs and service transitions independently."""
from classes112 import *
import statistics
DST=X/'checks/loops'/digest(Path(__file__))[:10]
BASE=X/'checks/roots'/digest(X/'roots112.py')[:10]
PREFIX='grpo-g4-grpo-s95002-retry-16-groups'
def key(view):
    cells,geo,vec=observation(view)
    return cells.tobytes(),geo,vec.tobytes()
def trace(r,row):
    sim=course.CourseRide(row);seen={};jump=None;steps=[]
    for j,c in enumerate(r['commands']):
        view=sim.view();v=key(view)
        if v in seen:
            if jump is None:jump=(seen[v],j-seen[v])
            require(c==r['commands'][seen[v]],'different action on same input')
            begin,period=jump
            require(seen[v]==begin+(j-begin)%period and steps[seen[v]][0]==v,'nonperiodic')
        else:
            require(jump is None,'departed from cycle')
            seen[v]=j
        prev=sim.env.position
        reward,done=sim.step(int(c))
        require(done==(j+1==r['steps']),'earlier terminal')
        x,y=sim.env.position
        service=sim.env.level.grid[y][x] if (x,y)!=prev else None
        steps.append((v,service))
    require(sim.record()==r,'training physics')
    require(sum(s=='F' for _,s in steps)==r['refuels'] and sum(s=='R' for _,s in steps)==r['repairs'],'visits')
    a,b=jump if jump else (len(steps),0)
    require(not jump or (not r['success'] and a+b<len(steps)),'cycle prior to success')
    cyc=0 if not b else (len(steps)-a)//b
    return dict(name=r['name'],status=r['status'],steps=len(steps),prefix=a,period=b,repeats=cyc,unique=len(seen),
        cycle_actions=r['commands'][a:a+b],cycle_steps=len(steps)-a,
        visit_F=r['refuels'],visit_R=r['repairs'],cyclic_F=sum(s=='F' for _,s in steps[a:]),cyclic_R=sum(s=='R' for _,s in steps[a:]),
        reward=r['actual_return'],bumps=r['bumps'])
def describe(rows):
    r={k:sum(f[k] for f in rows) for k in ('steps','cycle_steps','unique','visit_F','visit_R','cyclic_F','cyclic_R','bumps')}
    r.update(n=len(rows),median_steps=statistics.median(f['steps'] for f in rows),status=Counter(f['status']for f in rows),
             repeated=sum(bool(f['period'])for f in rows),period=Counter(str(f['period']) for f in rows if f['period']),
             successful=sum(f['status']=='SUCCESS' for f in rows),visited_F=sum(f['visit_F']>0 for f in rows),visited_R=sum(f['visit_R']>0 for f in rows))
    return r
def main():
    torch.set_num_threads(1)
    here=X/'head'/('A')/(PREFIX+'-131072')
    src={'B12-archived':BASE/'B12/archived/dev.json','B12-fixed':BASE/'B12/fixed/dev.json','B12':X/'early/A/B12/dev.json',
         'D25-archived':F/'runs'/PREFIX/'131072/dev/rides.json','D25':here/'dev.json'}
    reg=pin(DST,dict(inputs='Full saved E-0018 commands with terminal conditions. No samples and no loading the model.',archive=digest(A/'seal.json')),
            [Path(__file__),X/'classes112.py',e(94)/'policy_impl.py',e(95)/'runtime.py',e(101)/'course.py',*src.values(),
                BASE/'B12/verified.json',BASE/'D25-131072/verified.json'])
    dev={v['name']:v for v in course.assess_rows('dev')}
    out={}
    for tag,p in src.items():
        rides=read(p)
        if tag!='D25-archived':require(digest(p)==read(p.parent/'score.json')['tape'],'integrity')
        independent=routes(rides)
        analysis=[trace(r,dev[r['name']]) for r in rides]
        result=describe(analysis)
        result['limit_only']=describe([r for r in analysis if r['status']=='LIMIT']) if any(r['status']=='LIMIT'for r in analysis) else {}
        print(tag,{k:v for k,v in result.items() if k not in ('period','limit_only')},flush=True)
        out[tag]=dict(data=save(DST/(tag+'.json'),dict(traces=analysis,labels=independent)),stats=result)
    save(DST/'verified.json',dict(registration=reg,data=out,change=compare(read(src['B12']),read(src['D25']))))
    print(name(DST))
if __name__=='__main__':main()
