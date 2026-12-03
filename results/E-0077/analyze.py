"""Reconcile common-input held projections, native outcomes and physical CUDA evidence."""
from collections import Counter
import json
from native import BANKS,HERE,RUNS,bank,lines,read,save,schedule,sha

PHASES=("LS02U","LS02I","LS02S","LS04U","LS04I","LS04S")
COMPARE=(("LS02U","LS02I"),("LS02U","LS02S"),("LS02I","LS02S"),("LS04I","LS04S"),
         ("LS04U","LS04S"),("LS02S","LS04S"),("LS02I","LS04I"),("LS02U","LS04U"),("LS02U","LS04S"))

def summary(rows):
    stats=Counter()
    for r in rows:stats.update(r["diagnostics"])
    return dict(n=len(rows),success=sum(r["success"] for r in rows),steps=sum(r["steps"] for r in rows),
         terminals=Counter(r["status"] for r in rows),diagnostics=stats,refuels=sum(r["refuels"] for r in rows),
         repairs=sum(r["repairs"] for r in rows),maps_with={k:sum(r["diagnostics"][k]>0 for r in rows) for k in stats})

def compare(a,b):
    return dict(gained=[n for n in a if b[n]["success"]>a[n]["success"]],
                lost=[n for n in a if b[n]["success"]<a[n]["success"]],
                identical=sum(a[n]["moves"]==b[n]["moves"] for n in a))

def main():
    inp=read(RUNS/"LS01H/inputs.json")
    held_rows=lines(RUNS/"LS01H/episodes.jsonl");h=read(RUNS/"LS01H/summary.json")
    assert [r["name"] for r in held_rows]==inp["names"] and len(set(inp["names"]))==160
    assert h["episodes"]==sha(RUNS/"LS01H/episodes.jsonl")
    cases=[]
    for r in held_rows:
        for e in r["events"]:
            assert set(e["S"])<=set(range(8)) and set(e["I"])<=set(range(8))
            if e["l"] is None:assert e["I"]==e["S"] and e["FI"]==e["FS"]
            if e["correct"] and e["I"]!=e["S"]:
                score=lambda k:len(set(e[k])&set(e["correct"]))/max(1,len(e[k]))
                cases.append(dict(name=r["name"],step=e["step"],public_target=e["t"],extra=e["l"],independent=e["I"],
                                   joint=e["S"],correct=e["correct"],delta=score("S")-score("I")))
    h["examples"]=dict(helped=next((x for x in cases if x["delta"]>0),None),
                       harmed=next((x for x in cases if x["delta"]<0),None),
                       changed_helpful=sum(x["delta"]>0 for x in cases),changed_harmful=sum(x["delta"]<0 for x in cases),
                       changed_tied=sum(x["delta"]==0 for x in cases))
    dev={};tables={};expected={r["name"] for r in bank("dev")}
    for phase in PHASES:
        path=RUNS/phase/"episodes.jsonl";rr=lines(path)
        assert len(rr)==100 and {r["name"] for r in rr}==expected
        assert all(r["steps"]==len(r["moves"]) and set(r["moves"])<=set("01234567") for r in rr)
        table=summary(rr)
        table["families"]={f:summary([r for r in rr if r["family"]==f]) for f in sorted({r["family"] for r in rr})}
        table["sha256"]=sha(path)
        assert read(RUNS/phase/"summary.json")["episodes"]==table["sha256"]
        table["seconds_inputs_to_summary"]=(RUNS/phase/"summary.json").stat().st_mtime-(RUNS/phase/"inputs.json").stat().st_mtime
        tables[phase]=table;dev[phase]={r["name"]:r for r in rr}
    pairs={a+"_"+b:compare(dev[a],dev[b]) for a,b in COMPARE}
    training=[];updates=[]
    for phase in ("LS03P","LS03T"):
        training+=lines(RUNS/phase/"episodes.jsonl");updates+=lines(RUNS/phase/"updates.jsonl")
    expected_jobs=[(u,n,s) for u,block in enumerate(schedule(bank("train")),1) for n,s in block]
    assert len(training)==400 and [u["update"] for u in updates]==list(range(1,41))
    assert [(r["update"],r["sampled"]["name"],r["seed"]) for r in training]==expected_jobs
    names={r["sampled"]["name"] for r in training}
    assert len(names)==400 and not names.intersection(inp["names"])
    for r in training:
        a,b=r["sampled"],r["control"]
        assert a["name"]==b["name"] and abs(a["reward"]-b["reward"]-r["advantage"])<1e-10
        for t in (a,b):
            reward=t["success"]+.12*max(-1,min(1,(t["d_start"]-t["d_end"])/max(1,t["d_start"])))-.0005*min(t["steps"],200)
            assert abs(reward-t["reward"])<1e-10 and len(t["moves"])==t["steps"]
    fit=dict(pairs=len(training),unique_maps=len(names),held_overlap=0,first=updates[0],updates=len(updates),
        positive_gradients=sum(m["gradient"]>0 for m in updates),changed_probability_updates=sum(m["changed_prob"]>0 for m in updates),
        peak=max(m["peak"] for m in updates),max_error=max(m["cpu_cuda_error"] for m in updates),
        decisions=sum(m["decisions"] for m in updates),sampled=summary([r["sampled"] for r in training]),
        control=summary([r["control"] for r in training]))
    save(HERE/"results.json",dict(math=read(RUNS/"LS00/summary.json"),held=h,training=fit,dev=tables,paired=pairs,
         freeze=read(HERE/"freeze.json"),banks={k:v[1] for k,v in BANKS.items()}))
    print("Scores",[(k,v["success"]) for k,v in tables.items()])
    print("Training",fit["pairs"],fit["sampled"]["steps"],fit["control"]["steps"],fit["peak"])
if __name__=="__main__":main()
