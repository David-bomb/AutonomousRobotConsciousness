"""Audit certificates and pair pre-registered full-episode outcomes from raw logs."""
from collections import Counter,defaultdict
from run_cert import HERE,ROOT,RUN,DEV,lines,read,digest,save,codes

def main():
    stats=defaultdict(Counter);examples={};scenes=0;states=0
    for row in lines(RUN/"C01/truth.jsonl"):
        scenes+=1
        for p in row["panels"]:
            states+=1
            for k,a,r,l,u,st,n,actual,optimal in p["checks"]:
                name={-1:"NO",0:"MAYBE",1:"EXISTS",2:"WITNESS"}[st]
                stats[name]["total"]+=1;stats[name]["true_downhill"]+=int(optimal)
                if name=="NO" and l<=r:stats[name]["additional"]+=1
                descr=("interval_missed" if name=="NO" and l<=r else
                       "exists_wrong_in_actual" if name=="EXISTS" and not optimal else None)
                if descr and descr not in examples:
                    examples[descr]=dict(map=row["name"],step=p["step"],position=p["position"],service="FR"[k],
                         action=a,reading=r,optimistic=l,known=u,status=name,nodes=n,actual_next_distance=actual)
    save(HERE/"certificates.json",dict(maps=scenes,snapshots=states,by_status=stats,examples=examples))
    results={p:lines(RUN/p/"dev.jsonl") for p in ("C00","C02","C04","C05")}
    pairs={}
    for a,b in (("C00","C02"),("C00","C04"),("C02","C04"),("C04","C05")):
        pair=[];diff=0
        for r,s in zip(results[a],results[b],strict=True):
            assert r["name"]==s["name"]
            if r["moves"]==s["moves"]:continue
            i=next((i for i,(x,y) in enumerate(zip(r["moves"],s["moves"])) if x!=y),None)
            assert i is not None
            event=next((e for e in s["offers"] if e[0]==i),None)
            earlier=next((e for e in r["offers"] if e[0]==i),None)
            pair.append(dict(name=s["name"],family=s["family"],delta=s["success"]-r["success"],
                before=r["status"],after=s["status"],step=i,old=int(r["moves"][i]),new=int(s["moves"][i]),
                offer_after=event,offer_before=earlier))
        pairs[a+"-"+b]=dict(gained=[r["name"] for r in pair if r["delta"]==1],
                             lost=[r["name"] for r in pair if r["delta"]==-1],different=pair)
    save(HERE/"paired.json",pairs)
    totals={}
    for p,rows in results.items():
        events=[o for r in rows for o in r["offers"]]
        totals[p]=dict(success=sum(r["success"] for r in rows),offers=len(events),accepted=sum(o[-1] for o in events),
                    offer_maps=sum(bool(r["offers"]) for r in rows),intervened_maps=sum(r["original"]!=r["moves"] for r in rows),
                    target_nearest_proven=sum(o[-3] for o in events),terminations=Counter(r["status"] for r in rows),
                    families=read(RUN/p/"summary.json")["families"])
    eps=[v for i in range(1,9) for v in read(RUN/("C03P" if i==1 else "C03T")/f"episodes-{i:02}.json")]
    assert len(eps)==len({r["name"] for r in eps})==96
    delta=[read(RUN/("C03P" if i==1 else "C03T")/f"delta-{i:02}.json") for i in range(1,9)]
    save(HERE/"summary.json",dict(dev=totals,rl=dict(episodes=len(eps),offered=sum(bool(r["offers"]) for r in eps),
                    intervened=sum(r["original"]!=r["moves"] for r in eps),
                    peak_reserved=max(d.get("peak_reserved",0) for d in delta),first=delta[0])))
    weight=RUN/"C03T/frozen.pt";ref=RUN/"C04/dev.jsonl"
    files=codes()
    for path in (DEV,weight,ref,HERE/"replay_dev.py",HERE/"paired.json"):
        files[path.relative_to(ROOT).as_posix()]=digest(path)
    save(HERE/"handoff-manifest.json",dict(code_and_data=files,dev_reference=ref.relative_to(HERE).as_posix(),
                    weights=weight.relative_to(HERE).as_posix(),score=totals["C04"]["success"],run="C04"))
    print(stats,[(p,totals[p]["success"]) for p in results])

if __name__=="__main__":main()
