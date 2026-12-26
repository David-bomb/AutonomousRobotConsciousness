"""Held geometry evaluation with post-prediction wall, gauge and complete-route targets."""
from common import HERE,FRESH,FAMILIES,env,step,Status,q9,legal,read,write,sha,snapshot
from worlds import infer,fastest,MODES,posterior
from readout import field
from verify_fast import neighbors,INF
from collections import Counter,deque
import json
import numpy as np

def geometry_check(grid,v,old,exact):
    h,w=len(grid),len(grid[0]);p=v.position;g=neighbors(grid)
    assert all("?" not in row for row in grid) and all(c=="#" for c in grid[0]+grid[-1])
    assert all(row[0]==row[-1]=="#" for row in grid)
    assert all(c=="?" or c==grid[y][x] for y,row in enumerate(v.memory) for x,c in enumerate(row))
    def bfs(sites):
        d={s:0 for s in sites};queue=deque(sites)
        while queue:
            loc=queue.popleft()
            for n in g[loc]:
                if n is not None and n not in d:d[n]=d[loc]+1;queue.append(n)
        return d
    isolated=len(g)-len(bfs([p]))
    dxy=v.last_move.value if v.moved else (0,0);pr=(p[0]-dxy[0],p[1]-dxy[1]);gauges=[]
    for s in "FR":
        sites=[pt for pt in g if grid[pt[1]][pt[0]]==s];assert len(sites)==2
        d=bfs(sites);gauges.append([d.get(p,INF),d.get(pr,INF)])
    if exact:
        assert [i[0] for i in gauges]==[v.fuel_distance,v.repair_distance]
        assert all(prev is None or gauges[j][1]==prev for j,prev in enumerate(old))
    return gauges,isolated

def spatial_scores(true,v,counts,den):
    if not den:return None
    b=np.array([[c!="#" for c in row] for row in true],bool);hidden=np.array([[c=="?" for c in row] for row in v.memory],bool)
    hidden[[0,-1],:]=False;hidden[:,[0,-1]]=False
    yy,xx=np.indices(b.shape);door=(xx+yy)%2==1;anchor=(xx%2==1)&(yy%2==1)
    shift=lambda a,dx,dy:np.roll(a,(-dy,-dx),(0,1))
    patterns=(((0,0),),((0,0),(1,0)),((0,0),(0,1)),((0,0),(1,0),(0,1),(1,1)),
              ((0,0),(1,0),(0,1)),((0,0),(-1,0),(1,0)),((0,0),(0,-1),(0,1)))
    items={}
    for j,offsets in enumerate(patterns):
        target=np.logical_and.reduce([shift(b,dx,dy) for dx,dy in offsets])
        mask=np.logical_and.reduce([shift(hidden,dx,dy) for dx,dy in offsets])
        if j>=4:mask&=anchor
        def measure(name,m):
            if m.any():items[name]=[float(np.square(counts[j][m]/den-target[m]).sum()),int(m.sum())]
        measure(("cell","east","south","square","turn","straight-ew","straight-ns")[j],mask)
        if j==0:measure("door",mask&door)
    return items

def observe(e,old,truthgrid,budget):
    v=e.view;own=int(np.argmax(q9(v,old)));allowed=legal(v);h,w=len(v.memory),len(v.memory[0]);pred={}
    for fam in MODES:
        occupancy=np.zeros((2,7,h,w),np.int32)
        vote,gradient,st,samples=infer(v,old,fam,budget,save=True,occupancy=occupancy)
        fields=field(vote,gradient,st);native,robust,opt,soft=fields[:4];preference=.5*opt+.35*soft+.15*robust
        choice=max(allowed,key=lambda a:(preference[a],native[a],a==own,-a)) if st[7] else own
        grids=[]
        for k,b in enumerate(samples):
            if not b.any():grids.append(None);continue
            grid=[row.tobytes().decode() for row in b];gauges,isolated=geometry_check(grid,v,old,k>=2)
            grids.append(dict(grid=grid,gauges=gauges,unreachable_open=isolated))
        pred[fam]=dict(stats=st.tolist(),votes=vote.tolist(),gradient=gradient.tolist(),recommended=choice,samples=grids,
                spatial=[spatial_scores(truthgrid,v,occupancy[0],st[2]),spatial_scores(truthgrid,v,occupancy[1],st[6])])
    # Oracle labels appear only after all three ordinary-input forward passes finish.
    true=fastest(truthgrid,v.position,(v.fuel,v.health),e.steps%2)
    sensor=[]
    from common import MOVES
    for kind in "FR":
        d=e._lengths[kind];values=[-9]*8
        for a in allowed:
            dx,dy=MOVES[a].value;values[a]=d[e.position]-d[(e.position[0]+dx,e.position[1]+dy)]
        sensor.append(values)
    return dict(step=e.steps,view=snapshot(v),previous=old,legal=allowed,w9=own,true_fastest=true.tolist(),
                true_gradient=sensor,posterior=posterior(v,old).tolist(),models=pred)

def summarize(records):
    result={}
    for kind in MODES:
        c=Counter();pixel={};phase={s:Counter() for s in ("start","later")};block={}
        for record_path in records:
            row=read(record_path)
            for z in row["states"]:
                m=z["models"][kind];st=m["stats"];v=np.array(m["votes"]);native=np.array(z["true_fastest"]);own=z["w9"];allowed=z["legal"]
                s=phase["start" if z["step"]==0 else "later"];k=Counter(states=1,proposals=st[0],unique=st[2],exact=st[6],coverage=st[6]>0,
                    at_least_two=st[6]>=2,at_least_four=st[6]>=4,stored_proposals=sum(i is not None for i in m["samples"][:2]),
                    stored_matches=sum(i is not None for i in m["samples"][2:]))
                for j,stored in enumerate(m["samples"]):
                    if stored and stored.get("unreachable_open",0):k["disconnected_"+("raw" if j<2 else "exact")]+=1
                k["family_top1"]+=int(np.argmax(z["posterior"])==FAMILIES.index(row["family"]))
                shortest=int(min(native));a=m["recommended"]
                if shortest<INF:
                    k["winnable"]+=1;k["oracle_opt"]+=native[a]==shortest;k["w9_opt"]+=native[own]==shortest
                    k["viable"]+=native[a]<INF;k["w9_viable"]+=native[own]<INF
                    k["better_true_route"]+=native[a]<native[own];k["worse_true_route"]+=native[a]>native[own]
                if st[7] and shortest<INF:k["length_mae_sum"]+=abs(st[8]/st[7]-shortest);k["length_mae_n"]+=1
                if st[15]:
                    estimated=v[0,1:]/st[15]
                    k["viability_brier_sum"]+=float(np.square(estimated[allowed]-(native[allowed]<INF)).sum());k["viability_brier_n"]+=len(allowed)
                g=np.asarray(m["gradient"])
                for j,kind2 in enumerate("FR"):
                    truth=z["true_gradient"][j]
                    if max(truth)!=1 or len(allowed)<2:continue
                    b=max(allowed,key=lambda x:(g[j,x],x==own,-x)) if st[6] else own
                    k[kind2+"_examples"]+=1;k[kind2+"_down"]+=truth[b]==1;k[kind2+"_w9_down"]+=truth[own]==1
                for s0,score in zip(("proposed","exact"),m["spatial"]):
                    if score:
                        for key,(square,n) in score.items():
                            a0=pixel.setdefault(s0+"/"+key,[0.,0]);a0[0]+=square;a0[1]+=n
                c.update(k);s.update(k);block.setdefault(row["tier"],Counter()).update(k)
        def py(values):return {k:v.item() if hasattr(v,"item") else v for k,v in values.items()}
        result[kind]=dict(counts=py(c),position={k:py(v) for k,v in phase.items()},tiers={k:py(v) for k,v in block.items()},
             brier={k:dict(summed=a,n=b,mean=a/b) for k,(a,b) in pixel.items()})
    return result

def main():
    lock=read(HERE/"fit-freeze.json");assert all(sha(HERE/k)==v for k,v in lock["files"].items());budget=lock["budget"]
    rows=[json.loads(line) for path in sorted(FRESH.glob("valid-*.jsonl")) for line in path.read_bytes().splitlines()]
    assert len(rows)==800;counts=Counter();records=[]
    for r in rows:
        t=r["tier"];dest=HERE/"validation"/(r["name"]+".json");later=counts[t]<50;counts[t]+=1
        if not dest.exists():
            e=env(r);old=(None,None);states=[observe(e,old,r["grid"],budget)]
            if later:
                for _ in range(3):
                    if e.status is not Status.RUNNING:break
                    old=step(e,int(np.argmax(q9(e.view,old))))
                if e.status is Status.RUNNING:states.append(observe(e,old,r["grid"],budget))
            write(dest,dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],family=r["family"],states=states))
        records.append(dest)
        if len(records)%50==0:print("held prediction",len(records),flush=True)
    summary=summarize(records);write(HERE/"validation-summary.json",dict(splits=counts,maps=len(records),budget=budget,models=summary))
    print("held summaries",{k:{j:z["counts"][j] for j in ("states","coverage","exact","oracle_opt","w9_opt")} for k,z in summary.items()},flush=True)
if __name__=="__main__":main()
