"""Independently verify freeze, all D01 contrasts, and actual service distances in conflict traces."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
import torch
from check_descent import HERE,ROOT,graph,distances
BR=HERE.parent
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]
def main():
    source=BR/"handoff.json"
    h=read(source)
    zipfile=BR/"F01-source.zip"
    assert sha(zipfile)==h["snapshot_sha256"] and h["runner_sha256"]==sha(HERE/"replay_pinned.py")
    with ZipFile(zipfile) as archive:
        assert set(h["runtime"])<=set(archive.namelist())
        for name in archive.namelist():
            assert ".." not in name.split("/") and not name.startswith("/") and archive.read(name)==(ROOT/name).read_bytes()
    assert all(sha(ROOT/k)==v for k,v in h["runtime"].items())
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)==h["dev_sha256"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    cases=rows(dev)
    bank={r["name"]:r for r in cases}
    baseline=ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
    assert sha(baseline)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    tables={"G05":{r["name"]:r for r in rows(baseline)}}
    graphs={}
    for name,r in bank.items():
        grid=r["grid"]
        adj=graph(grid)
        sites=[[(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c==k] for k in "FR"]
        start=next((x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c=="A")
        graphs[name]=(adj,[distances(adj,ss) for ss in sites],{p:distances(adj,[p]) for ss in sites for p in ss},start)
    scores={}
    diagnostics={}
    for k in ("initial","teacher","force","unary","hidden","u08","u16","u24"):
        rr=rows(BR/("D01-"+k+".jsonl"))
        assert len(rr)==len(bank)==100 and {r["name"] for r in rr}==set(bank)
        tables[k]={r["name"]:r for r in rr}
        ctr=Counter()
        for row in rr:
            name=row["name"]
            adj,sd,by_target,pos=graphs[name]
            w=len(bank[name]["grid"][0])
            assert len(row["moves"])==row["steps"] and row["success"]==(row["status"]=="SUCCESS")
            traces={t[0]:t for t in row["conflict_trace"]}
            assert len(traces)==row["metrics"].get("conflicts",0)
            for t,act in enumerate(map(int,row["moves"]),1):
                nxt=adj[pos].get(act,pos)
                if t in traces:
                    _,kind,target,d,actual,base,advice,action,red=traces[t]
                    dest=target%w,target//w
                    assert bank[name]["grid"][dest[1]][dest[0]]=="FR"[kind]
                    assert d==sd[kind][pos] and by_target[dest][pos]==actual
                    assert act==action and base!=advice and action in (base,advice)
                    assert red==(sd[kind][nxt]==d-1)
                    group="nearest" if actual==d else "other"
                    ctr[group+"_conflicts"]+=1
                    if action==advice:
                        ctr[group+"_accepted"]+=1
                        ctr[group+"_accepted_decreasing"]+=red
                pos=nxt
        scores[k]=sum(r["success"] for r in rr)
        report=read(BR/("D01-"+k+"-end.json"))
        for g in ("nearest","other"):
            for z in ("conflicts","accepted"):
                assert ctr[g+"_"+z]==report["metrics"].get(g+"_"+z,0)
        assert scores[k]==report["score"]
        diagnostics[k]=dict(ctr)
    chosen=min((8,16,24),key=lambda u:(-scores[f"u{u:02}"],u))
    choice=f"u{chosen:02}"
    assert choice==h["checkpoint"] and h["score"]==scores[choice] and h["reference"]=="D01-"+choice+".jsonl"
    assert sha(BR/h["reference"])==h["reference_sha256"]
    combo=torch.load(BR/h["weights"],map_location="cpu",weights_only=True)
    for k,p in (("mask",BR/"S01-both.pt"),("gate",BR/f"R01-{choice}.pt")):
        assert sha(p)==h[k+"_sha256"]
        state=torch.load(p,map_location="cpu",weights_only=True)
        assert set(state)==set(combo[k]) and all(torch.equal(v,combo[k][name]) for name,v in state.items())
    pairs={}
    for a,b in (("G05","force"),("G05",choice),("teacher",choice),("initial","teacher"),("unary","teacher"),("hidden","teacher")):
        x,y=tables[a],tables[b]
        pairs[a+" -> "+b]=dict(gain=sum(y[n]["success"]>x[n]["success"] for n in bank),
            loss=sum(y[n]["success"]<x[n]["success"] for n in bank),different_traces=sum(x[n]["moves"]!=y[n]["moves"] for n in bank))
    h["selection"]=dict(checkpoint=choice,scores=scores,paired=pairs,actual_conflicts=diagnostics)
    h["received_handoff_sha256"]=sha(source)
    with (HERE/"F01-pins.json").open("x",encoding="utf-8") as file:
        json.dump(h,file,indent=2)
    print("Selected",choice,"score",scores[choice],"canonical parts matched")
if __name__=="__main__":
    main()
