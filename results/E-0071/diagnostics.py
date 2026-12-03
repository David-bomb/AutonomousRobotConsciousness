"""Known-geometry placement inference and evaluation on held native BlindViews."""
from collections import Counter,defaultdict
import math
import numpy as np
from run import OLD,OLD_TRIPS,OUT,Environment,Status,BlindView,MOVES,Policy,sha,split,bank,labels,rows,read,save,append,pool,cached
from policy_impl import prior,analyze
from maze.grid import destination,wave
MODES=("full","uniform","noB","density")
def targets(level,label):
    grid=np.array([list(r) for r in level.grid]);h,w=grid.shape
    pos=level.start[1]*w+level.start[0];goal=level.goal[1]*w+level.goal[0]
    f=np.flatnonzero(grid=="F");r=np.flatnonzero(grid=="R")
    sites=np.ascontiguousarray(np.r_[goal,f,r],np.int32)
    kinds=np.ascontiguousarray(np.repeat([0,1,2],[1,len(f),len(r)]),np.int32)
    seq=[int(np.flatnonzero(sites==y*w+x)[0]) for x,y in label["sites"]]
    assert [("B","F","R")[kinds[j]] for j in seq]==list(label["kinds"]) and len(seq)<=2
    return grid!="#",sites,kinds,seq,pos
def info(tab,ids):
    seq=[*ids,0,0];i,j=seq[:2];first=tab.sum(1)
    return dict(first=int(first.argmax()),hit=bool(first.argmax()==i),p=float(first[i]),nll=float(-np.log(max(first[i],1e-12))),
                order_prob=float(tab[i,j]),order_hit=bool(np.argmax(tab)==i*len(first)+j),alts=int((tab>1e-12).sum()),first_mass=first.tolist())
def oracle_job(job):
    case,lab=job;grid,sites,kinds,seq,s=targets(case[2],lab);law=analyze(grid,s,sites,kinds,[s]);assert law is not None
    post,facts,_,_=law
    assert facts[0,4]>=10 and facts[0,0]>0
    return dict(name=lab["name"],family=lab["family"],truth=seq,sites=sites.tolist(),types=kinds.tolist(),
                full=info(post[0],seq),prior=info(prior(kinds),seq),pB=facts[0,0],log_station=facts[0,1],roads=int(facts[0,3]),d=int(facts[0,4]),rank=int(facts[0,5]))
def PL01():
    chosen=split()["oracle"];cases=bank("T01");ll=labels();rr=[]
    with pool() as ex:
        for v in ex.imap(oracle_job,[(cases[n],ll[n]) for n in chosen]):
            append("PL01-maps.jsonl",v);rr.append(v)
    def score(sub):
        return {k:{m:float(np.mean([v[k][m] for v in sub])) for m in ("hit","nll","order_hit","order_prob","alts")} for k in ("full","prior")}
    assert len(rr)==480
    sections={"all":dict(n=len(rr),scores=score(rr))}
    for key in sorted({v["family"] for v in rr})+["order0","order1","order2"]:
        ss=[v for v in rr if key in (v["family"],"order"+str(len(v["truth"])))]
        if ss:sections[key]=dict(n=len(ss),scores=score(ss))
    counter=sorted(rr,key=lambda v:v["full"]["p"]-v["prior"]["p"])[:8]
    save("PL01-summary.json",dict(maps=len(rr),sections=sections,counterexamples=counter))
def map_job(job):
    case,rec,lab,group=job;net=cached("before.pt");actor=Policy(net);e=Environment(case[2])
    board,sites,kinds,seq,actual_start=targets(case[2],lab);w=board.shape[1];oldvis=set();wanted=set(rec["snapshots"])
    # These true fields and the actual visit history remain inside the T01 measurement process.
    fields={}
    for t in set([0,*seq]):
        site=int(sites[t]);fields[t]={y*w+x:d for (x,y),d,_ in wave(e.level.grid,[(site%w,site//w)])}
    obs=[];samples=[];panels=[]
    for step,act in enumerate(rec["moves"]):
        if step in wanted:
            v=BlindView.observe(e.view);x,b,d=actor.inputs(v,True)
            assert np.array_equal(d["sites"],sites);laws=d["laws"];pos=v.position[1]*w+v.position[0]
            current=next((j for j in seq if int(sites[j]) not in oldvis),0)
            field=fields[current];length=field[pos];assert length>0
            optimal=np.zeros(8,bool)
            for a,m in enumerate(MOVES):
                q=destination(e.level.grid,v.position,m)
                if q is not None:optimal[a]=field.get(q[1]*w+q[0],-2)==length-1
            assert optimal.any()
            truefirst=seq[0] if seq else 0
            rr=dict(name=rec["name"],family=rec["family"],step=step,initial=step==0,covered=bool(laws),current=current,
                true_first=truefirst,truth_seq=seq,truth_action=np.flatnonzero(optimal).tolist(),sites=sites.tolist(),
                actual_start=actual_start,possible_count=len(d["possible"]),start_possible=actual_start in d["possible"],
                starts=d["starts"].tolist(),start_chosen=actual_start in d["starts"],world_ids=[z[4] for z in laws],modes={})
            for mode,z in d["results"].items():
                if z is None:continue
                votes=z["votes"].sum(1);a=int(votes.argmax()) if votes.max()>0 else -1
                first=int(z["first"].argmax());now=int(z["current"].argmax())
                rr["modes"][mode]=dict(move=a,hit=bool(a>=0 and optimal[a]),first=first,first_hit=first==truefirst,p_first=float(z["first"][truefirst]),
                     current=now,current_hit=now==current,p_current=float(z["current"][current]),positive=z["positive"],fallback=bool(z["fallback"]),
                     ess=float(z["ess"]),world_ess=float(z["world_ess"]),max_weight=float(z["max_weight"]),max_world=float(z["max_world"]),
                     world_weights=z["weights"].sum(1).tolist(),move_weights=votes.tolist())
            rr["short_pairs"]=int(sum((l[1][:,4]<10).sum() for l in laws))
            rr["pairs"]=len(laws)*len(d["starts"])
            obs.append(rr);samples.append((x,b,(optimal/optimal.sum()).astype(np.float32)))
            if group=="diagnostic":
                panels.append({f"{k}_order":z[0] for k,z in enumerate(laws)}|{f"{k}_factors":z[1] for k,z in enumerate(laws)})
        e.step(MOVES[int(act)])
        if e.moved and e.view.window[1][1] in "FR":oldvis.add(e.position[1]*w+e.position[0])
    assert e.status.name==rec["status"] and e.steps==rec["steps"] and e.refuels==rec["refuels"] and e.repairs==rec["repairs"] and len(obs)==len(wanted)
    return obs,samples,panels
def summarize(rr):
    names=sorted({v["name"] for v in rr});assert len(names)==160
    groups=defaultdict(list)
    for x in rr:groups[x["name"]].append(x)
    def section(keep):
        ds=defaultdict(lambda:defaultdict(list))
        for n in names:
            def add(k,v):ds[k][n].append(v)
            for x in groups[n]:
                if not keep(x):continue
                cover=x["covered"];add("coverage",cover);add("start_possible",x["start_possible"]);add("start_chosen",x["start_chosen"])
                add("worlds",len(x["world_ids"]));add("pairs",x["pairs"]);add("short_pairs",x["short_pairs"])
                if cover:
                    add("raw_move_diff",x["modes"]["full"]["move"]!=x["modes"]["uniform"]["move"])
                    add("raw_first_diff",x["modes"]["full"]["first"]!=x["modes"]["uniform"]["first"])
                for m in MODES:
                    y=x["modes"].get(m,{})
                    for k in ("first_hit","current_hit","hit"):add(m+"_"+k,y.get(k,False))
                    for k in ("p_first","p_current"):add(m+"_nll_"+k,-math.log(max(1e-12,y.get(k,0.))))
                    if cover:
                        for k in ("first_hit","current_hit","hit","positive","fallback","ess","world_ess","max_weight","max_world"):add(m+"_covered_"+k,y[k])
        return {k:dict(n=sum(map(len,v.values())),maps=len(v),mean=float(np.mean([np.mean(a) for a in v.values()]))) for k,v in ds.items()}
    sec={"all":section(lambda x:True),"initial":section(lambda x:x["initial"]),"late":section(lambda x:not x["initial"])}
    for f in sorted({v["family"] for v in rr}):sec[f]=section(lambda x:x["family"]==f)
    errors=[x for x in rr if x["covered"] and x["modes"]["full"]["move"]!=x["modes"]["uniform"]["move"] and not x["modes"]["full"]["hit"]]
    save("PL02d-counterexamples.json",errors[:8])
    save("PL02d-summary.json",dict(snapshots=len(rr),covered=sum(x["covered"] for x in rr),maps=len(names),
         no_mass=sum(x["covered"] and x["modes"]["full"]["fallback"] for x in rr),
         different=sum(x["covered"] and x["modes"]["full"]["move"]!=x["modes"]["uniform"]["move"] for x in rr),
         sections=sec))
def PL02d():
    sets=split();cases=bank("T01");ll=labels();assert sha(OLD/"DS01-trips.jsonl")==OLD_TRIPS
    records={r["name"]:r for r in rows(OLD/"DS01-trips.jsonl")}
    with pool() as ex:
        for group in ("diagnostic","fit"):
            rr=[]
            for start in range(0,len(sets[group]),25):
                names=sets[group][start:start+25];samples=[];detail={};idx=0
                for n,(obs,ss,paneldata) in zip(names,ex.imap(map_job,[(cases[n],records[n],ll[n],group) for n in names]),strict=True):
                    assert all(v["name"]==n for v in obs)
                    for x in obs:append("PL02d-"+group+".jsonl",x)
                    if group=="diagnostic":
                        rr.extend(obs)
                        for one in paneldata:
                            detail.update({f"{idx}_{k}":v for k,v in one.items()});idx+=1
                    samples.extend(ss)
                x,b,y=map(np.stack,zip(*samples));f=OUT/f"PL02d-{group}-{start:04}.npz"
                np.savez_compressed(f,x=x,b=b,y=y,**detail)
                append("PL02d-shards.jsonl",dict(file=f.name,sha256=sha(f),group=group,names=names,snapshots=len(samples)))
                print(group,start+len(names),flush=True)
            if group=="diagnostic":summarize(rr)
