"""Pair full trajectories, compare the pre-registered T00 diagnostics, and freeze the handoff."""
from collections import Counter
from common import *

def compare(before,after):
    a={r["name"]:r for r in before};records=[]
    for s in after:
        r=a[s["name"]];diff=None
        if r["moves"]!=s["moves"]:
            diff=next(i for i,(l,h) in enumerate(zip(r["moves"],s["moves"])) if l!=h)
        records.append(dict(name=s["name"],family=s["family"],delta=s["success"]-r["success"],first=diff,
                   before=r["status"],after=s["status"],steps_before=r["steps"],steps_after=s["steps"]))
    return dict(gained=[r["name"] for r in records if r["delta"]>0],lost=[r["name"] for r in records if r["delta"]<0],
                different=sum(r["first"] is not None for r in records),maps=records)

def main():
    tags=("P00","P04R","P04D","P06","P07S","P07N");rows={p:lines(RUN/p/"dev.jsonl") for p in tags}
    assert sha(GREF)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    rows["G05"]=lines(GREF)
    pairs={a+"-"+b:compare(rows[a],rows[b]) for a,b in (("G05","P00"),("G05","P06"),("P00","P04R"),
                 ("P00","P04D"),("P04R","P04D"),("P04D","P06"),("P07S","P06"),("P07N","P06"))}
    save(HERE/"paired.json",pairs)
    info=lines(RUN/"P01/panels.jsonl");groupdata={}
    for p in ("P02R","P03R","P03D"):
        obs=read(RUN/p/"held.json")
        groupdata[p]={k:v for k,v in obs.items() if k!="by_map"}
    result=dict(dev={p:read(RUN/p/"summary.json") for p in tags},held=groupdata,
        oracle=dict(maps=len(info),addresses=sum(len(r["groups"]) for r in info),centers=sum(r["checked"] for r in info),
                    max_error=max(r["max_identity_error"] for r in info),isolated=sum(r["isolated"] for r in info),
                    fresh=sum(r["fresh"] for r in info)),
        stops={p:dict(Counter(r["status"] for r in rows[p])) for p in tags})
    episodes=[row for i in range(1,11) for row in read(RUN/("P05P" if i==1 else "P05T")/f"episodes-{i:02}.json")]
    held=set(split()["held"]);assert len(episodes)==len({r["name"] for r in episodes})==100
    assert not held.intersection(r["name"] for r in episodes)
    result["rl"]=dict(episodes=len(episodes),steps=sum(r["steps"] for r in episodes),
        pilot=read(RUN/"P05P/delta-01.json"),peak_reserved=max(read(RUN/("P05P" if i==1 else "P05T")/f"delta-{i:02}.json")["peak_reserved"] for i in range(1,11)))
    save(HERE/"summary.json",result)
    w=RUN/"P05T/frozen.pt";ref=RUN/"P06/dev.jsonl"
    files=codes()
    for path in (DEV,w,ref,HERE/"replay_dev.py",HERE/"paired.json",GREF):
        files[path.relative_to(ROOT).as_posix()]=sha(path)
    save(HERE/"handoff-manifest.json",dict(code_and_data=files,dev_reference=ref.relative_to(HERE).as_posix(),
             weights=w.relative_to(HERE).as_posix(),score=result["dev"]["P06"]["score"],run="P06"))
    print({p:result["dev"][p]["score"] for p in tags})
if __name__=="__main__":main()
