"""Matched physical T01 witness views. Full-map truth stays in this evaluator."""
from collections import Counter
import multiprocessing as mp
import time
from data73 import HERE,RUNS,WIT,bank,begin,env_for,panel,record,rows,setup,wave,write
from actor73 import BlindView,MOVES,Policy,fresh,np

def measured(task):
    r,path=task
    env=env_for(r);w=len(r["grid"][0])
    actors={arm:Policy(fresh(),arm) for arm in "UG"}
    roads={(x,y) for y,row in enumerate(r["grid"]) for x,c in enumerate(row) if c!="#"}
    undirected=sum(((x+1,y) in roads)+((x,y+1) in roads) for x,y in roads)
    rec=dict(name=r["name"],family=r["family"],truth_cyclic=undirected>=len(roads),views=[])
    commands=[]
    for depth in (.15,.55):
        stop=min(len(path)-2,int(depth*(len(path)-1)))
        while env.steps<stop:
            x,y=env.position;nx,ny=path[env.steps+1]
            a=next(i for i,m in enumerate(MOVES) if m.value==(nx-x,ny-y))
            env.step(MOVES[a]);commands.append(str(a))
            if env.position!=(nx,ny):raise AssertionError("witness blocked")
        v=BlindView.observe(env.view);entry=dict(depth=depth,step=env.steps,pos=v.position,readings=[v.fuel_distance,v.repair_distance])
        targets=[]
        for arm,actor in actors.items():
            start=time.perf_counter();x,b,t,d=actor.encode(v);targets.append(t)
            entry[arm]=dict(**d,seconds=time.perf_counter()-start)
            dist={q:z for q,z,_ in wave(env.level.grid,[(t%w,t//w)])}
            px,py=v.position
            correct=[i for i,m in enumerate(MOVES) if (px+m.value[0],py+m.value[1]) in dist
                     and dist[(px+m.value[0],py+m.value[1])]==dist[v.position]-1
                     and (not all(m.value) or ((px+m.value[0],py) in roads and (px,py+m.value[1]) in roads))]
            prop=x[:,1] if x[:,4].any() else x[:,0]
            mix=np.exp(b)
            entry.update(target=t,correct=correct)
            entry[arm].update(proposal=prop.tolist(),mass=float(prop[correct].sum()),top=int(prop.argmax()),
                         accuracy=int(int(prop.argmax()) in correct),mixture_mass=float(mix[correct].sum()))
        assert targets[0]==targets[1] and entry["U"]["eligible"]==entry["G"]["eligible"]
        rec["views"].append(entry)
    rec["witness_commands"]="".join(commands);return rec

def main():
    out=begin("CG01");rr=panel(bank("fit"));names={r["name"] for r in rr}
    paths={r["name"]:r["path"] for r in rows(WIT,names)};assert len(paths)==len(rr)==48
    data=[]
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for rec in pool.imap(measured,[(r,paths[r["name"]]) for r in rr]):
            record(out/"maps.jsonl",rec);data+=rec["views"]
    def summary(vs):
        if not vs:return dict(n=0)
        return dict(n=len(vs),top_disagree=sum(s["G"]["top"]!=s["U"]["top"] for s in vs),
            **{a:{k:float(np.mean([v[a][k] for v in vs])) for k in ("mass","accuracy","mixture_mass","seconds")} for a in "UG"},
            G_minus_U=float(np.mean([v["G"]["mass"]-v["U"]["mass"] for v in vs])))
    result=dict(all=summary(data),eligible=summary([v for v in data if v["U"]["eligible"]]),
                both_alive=summary([v for v in data if all(v[a]["reason"]=="sample" for a in "UG")]),
                fixed=summary([v for v in data if v["U"]["reason"]=="fixed"]),
                counts={a:dict(Counter(v[a]["reason"] for v in data)) for a in "UG"})
    write(out/"result.json",result);print(result)
if __name__=="__main__":main()
