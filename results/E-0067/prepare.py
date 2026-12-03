from collections import Counter
import itertools
import time
from scipy.sparse.csgraph import dijkstra
from common import *
from separators import Layout,gate_law,orient,unorient,completions


def maths(out):
    rng=np.random.default_rng(67001);checked=0
    # This enumeration draws each individual seed, including coinciding and clipped seeds.
    h=4;events=[((1<<min(n,h-y))-1)<<y for y in range(h) for n in (1,2,3)]
    brute=Counter()
    for n,p in enumerate((.5,.25,.25),1):
        for seq in itertools.product(events,repeat=n):
            bits=0
            for b in seq:bits|=b
            brute[bits]+=p/len(events)**n
    for chars in itertools.product("?#.",repeat=h):
        col="".join(chars)
        plus=sum(1<<j for j,c in enumerate(col) if c==".")
        minus=sum(1<<j for j,c in enumerate(col) if c=="#")
        expected=sum(v for bits,v in brute.items() if bits&plus==plus and not bits&minus)
        law=gate_law(col);actual=law.evidence if law else 0
        assert abs(actual-expected)<1e-12,(col,actual,expected)
        if law:
            for _ in range(8):
                bits=sum(1<<j for j,b in enumerate(law.sample(rng)) if b)
                assert bits&plus==plus and not bits&minus
        checked+=1
    rows=np.frombuffer("???#?????.??".encode("ascii")*4,np.uint8).reshape(4,12).copy()
    rows[0,3]=ord(".");rows[1,9]=ord("#")
    model=Layout(rows);w=rows.shape[1]
    def enumeration(x,positions):
        if x>=w-1:
            result=1.
            for j,c in enumerate(rows.T):
                col=c.tobytes().decode()
                if j in positions:
                    law=gate_law(col);result*=law.evidence if law else 0.
                elif "#" in col:return 0.
            return result
        return sum(enumeration(x+gap,positions+(x,)) for gap in range(3,8))/5
    expected=sum(enumeration(x,()) for x in (2,3,4))/3
    assert expected>0 and abs(expected-model.evidence)<1e-12
    for _ in range(100):
        grid=model.sample(rng);assert np.all(grid[rows==ord(".")]) and not grid[rows==ord("#")].any()
    for cfg in itertools.product((False,True),repeat=3):
        a=np.arange(21).reshape(3,7)
        assert np.array_equal(unorient(orient(a,cfg),cfg),a)
    blocked=np.array([[1,0],[0,1]],bool)
    assert np.isinf(dijkstra(graph(blocked),indices=0,unweighted=True)[3])
    e=Environment(Level.parse("repeat\n10 10\nA.B\n..."))
    v=BlindView.observe(e.view);p=Policy(initial())
    assert v.fuel_distance is None and v.repair_distance is None and p(v)==p(BlindView.observe(e.reset()))
    shell=np.full((15,18),ord("?"),np.uint8)
    shell[[0,-1],:]=ord("#");shell[:,[0,-1]]=ord("#")
    shell[3:7,4]=ord("#");shell[2,4]=ord(".")
    memory=tuple(r.tobytes().decode() for r in shell)
    worlds,stats=completions(memory,(1,1))
    assert len(worlds)==12 and all(z[1,1] and not z[0].any() for z in worlds)
    write(out/"result.json",dict(columns=checked,layout_evidence=expected,orientations=8,frame_particles=len(worlds)))


def snapshots(out,pilot):
    bank=read(admitted(BANK));paths={r["name"]:r["path"] for r in read(admitted(ROUTES))}
    panels=split()
    if pilot:ids=[i for fam in panels["fit"] for i in fam[:2]]
    else:
        n=json.loads((RUN/"W01p/budget.json").read_text())["per_family"]
        if not n:raise ValueError("pilot exceeds collection budget")
        ids=[i for fam in panels["fit"] for i in fam[2:n]]+sum(panels["tune"]+panels["held"],[])
    start=time.perf_counter();model=initial()
    for i in ids:
        r=bank[i];path=paths[r["name"]];e=environment(r);actor=Policy(model)
        physical=graph(np.array([list(row) for row in r["grid"]])!="#")
        truth={};steps=set(np.linspace(0,len(path)-2,5,dtype=int))
        for t,(p,q) in enumerate(zip(path,path[1:])):
            if tuple(p)!=e.position or e.status is not Status.RUNNING:raise ValueError("bad native witness")
            if t in steps:
                v=BlindView.observe(e.view);x,base,target=actor.inputs(v)
                record=dict(i=i,name=r["name"],family=r["family"],t=t,available=x is not None,base=base.tolist(),target=target)
                if x is not None:
                    xe,be,te=actor.inputs(v,True);assert np.array_equal(base,be) and target==te
                    if target not in truth:truth[target]=dijkstra(physical,indices=target,unweighted=True)
                    pos=p[1]*len(r["grid"][0])+p[0];ds=truth[target];legal=base>-999
                    dest=pos+OFFSETS[legal,0]+len(r["grid"][0])*OFFSETS[legal,1]
                    good=np.zeros(8,bool);good[legal]=ds[dest]+1==ds[pos]
                    assert good.any()
                    record.update(x=x.tolist(),equal=xe.tolist(),good=good.tolist())
                append(out/"observations.jsonl",record)
            mv=MOVES[tuple(map(tuple,OFFSETS)).index((q[0]-p[0],q[1]-p[1]))];e.step(mv)
        assert e.status is Status.SUCCESS
        append(out/"maps.jsonl",dict(i=i,steps=e.steps,samples=len(steps)))
    elapsed=time.perf_counter()-start
    write(out/"result.json",dict(maps=len(ids),seconds=elapsed))
    if pilot:
        n=next((v for v in (80,40,20) if 1.5*elapsed/len(ids)*(10*v+280)<=3600),0)
        write(out/"budget.json",dict(per_family=n,estimated=1.5*elapsed/len(ids)*(10*n+280),seconds=elapsed))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("W-MATH","W-LOCK","W01p","W01t"))
    tag=p.parse_args().tag;out=output(tag);torch.set_num_threads(1)
    if tag=="W-MATH":maths(out)
    elif tag=="W-LOCK":lock(out)
    else:snapshots(out,tag=="W01p")
