"""Check late survey component labels and first actions on the registered 153 actual training trips."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def reference(v):
    # Construct undirected edge sets independently. Diagonals require both orthogonal side cells.
    w,h=len(v.memory[0]),len(v.memory);text="".join(v.memory);n=len(text)
    verts={y*w+x for y in range(1,h-1) for x in range(1,w-1) if text[y*w+x]!="#"}
    optimistic={p:set() for p in verts};known={p:set() for p in verts if text[p]!="?"}
    for p in verts:
        for d in (1,w,w+1,w-1):
            q=p+d
            if q not in verts:continue
            mid=() if d in (1,w) else (p+w,q-w)
            if not all(t in verts for t in mid):continue
            optimistic[p].add(q);optimistic[q].add(p)
            if {p,q,*mid}<=known.keys():known[p].add(q);known[q].add(p)
    def flood(seed,edges,exclude):
        reached={seed};stack=[seed]
        while stack:
            for p in edges[stack.pop()]-reached-exclude:stack.append(p);reached.add(p)
        return reached
    start=v.position[0]+w*v.position[1];goal=start+v.dx+w*v.dy
    component=flood(start,known,set());unknown={p for p in verts if text[p]=="?"}
    if goal in component:return True,{p:3 for p in unknown}
    left=verts-component;classes={}
    while left:
        group=flood(next(iter(left)),optimistic,component);left-=group
        doors=set.union(*(optimistic[p]&component for p in group))
        target=goal in group or any(text[p] in "FR" for p in group)
        flags=int(target or len(doors)!=1)+2*int(target)
        classes.update(dict.fromkeys(group&unknown,flags))
    return False,classes


def measure(job):
    i,label,index=job;out=SURVEY/"exit-frontier-data";out.mkdir(exist_ok=True);path=out/f"{i:05}.json"
    if path.exists():return
    sys.path.insert(0,str(SURVEY))
    from clone_wave4 import env_for,MOVES
    from exit_frontier_policy import measure as policy,cells
    r=json.loads(source()[i]);tree=json.loads((SURVEY/"sequential-return-data"/path.name).read_bytes())
    old=json.loads((SURVEY/"late-reflection-data"/path.name).read_bytes())
    leaf=next(v for k,v in tree["leaves"].items() if "1" not in k)
    ticks={t["step"]:t["w9"] for t in old["measured"]};e=env_for(r);pair=(None,None);records=[];checked=0
    for step,a in enumerate(bytes.fromhex(leaf["actions"])):
        v=e.view
        if step in ticks:
            acts,meta=policy(v,pair,True)
            assert acts[0]==a==ticks[step]
            if index%9==0 and checked<3:
                w=len(v.memory[0]);p=v.position[0]+w*v.position[1];g=p+v.dx+w*v.dy
                expected,cls=reference(v);actual,labels=cells("".join(v.memory).encode(),w,len(v.memory),p,g)
                assert actual==expected and all(labels[j]==cls.get(j,0) for j in range(len(labels)))
                checked+=1
            records.append(dict(step=step,actions=acts,public=meta))
        pair=(v.fuel_distance,v.repair_distance);e.step(MOVES[a])
    assert e.status.name==old["outcome"]
    put(path,encode(dict(geometry=tree["geometry"],label=label,checks=checked,rows=records)))


def main():
    from pack_selection_runs import archive
    sample=sorted((int(k),v) for k,v in json.loads((HERE/"late-reflection-sample.json").read_bytes()).items())
    with ProcessPoolExecutor(1) as pool:
        for j,_ in enumerate(pool.map(measure,[(i,v,k) for k,(i,v) in enumerate(sample)])):
            if j%25==24:print(j+1,flush=True)
    stats={};files=[]
    for i,label in sample:
        p=SURVEY/"exit-frontier-data"/f"{i:05}.json";files.append(p);r=json.loads(p.read_bytes())
        c=stats.setdefault(label,Counter());c.update(maps=1,reference_checks=r["checks"],snapshots=len(r["rows"]))
        edits=set()
        for t in r["rows"]:
            a=t["actions"];c["outside_component"]+=t["public"].get("connected")==False
            for k in (1,2):
                if a[k]!=a[0]:edits.add(k);c[f"states_{k}"]+=1
        for k in edits:c[f"maps_{k}"]+=1
        c["maps_any"]+=bool(edits)
    archive("exit-frontier-pilot",files)
    report=dict(counts=stats,proceed=stats["failure"]["maps_any"]>=6,
        sample=digest(HERE/"late-reflection-sample.json"),archive=digest(HERE/"exit-frontier-pilot.zip"))
    put(SURVEY/"exit-frontier-pilot.json",encode(report));print(report,flush=True)

if __name__=="__main__":main()
