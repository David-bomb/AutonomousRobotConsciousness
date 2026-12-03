"""Reconcile recorded paired returns, predictions and realized decisions."""
from collections import Counter

from run import HERE, PHASES, RUNS, THRESHOLD, initial, lines, np, read, save, sha, torch


def mean(values):
    return float(np.mean(values)) if values else None


def group_metric(rows, fn):
    by_map = []
    flat = []
    for r in rows:
        values = [v for s in r["states"] if (v:=fn(s)) is not None]
        if values:
            by_map.append(mean(values))
            flat.extend(values)
    return dict(maps=len(by_map),states=len(flat),equal_map=mean(by_map),per_state=mean(flat))


def contrast(a,b):
    assert set(a)==set(b) and len(a)==100
    win = [k for k in a if b[k]["success"]>a[k]["success"]]
    loss = [k for k in a if b[k]["success"]<a[k]["success"]]
    changed = {}
    for k in win+loss:
        i = next(i for i,(l,r) in enumerate(zip(a[k]["moves"],b[k]["moves"])) if l!=r)
        changed[k]=dict(turn=i+1,old=a[k]["moves"][i],new=b[k]["moves"][i])
    return dict(gained=win,lost=loss,identical=sum(a[k]["moves"]==b[k]["moves"] for k in a),
                first_difference=changed)


def main():
    torch.set_num_threads(1)
    res={}
    episode={}
    for phase in PHASES:
        out=RUNS/phase
        meta=read(out/"summary.json")
        for p,expected in meta["artifacts"].items():
            assert sha(out/p)==expected, f"{phase}/{p} differs"
        res[phase]={k:v for k,v in meta.items() if k!="artifacts"}
        if phase!="PO02":
            episode[phase]=lines(out/"episodes.jsonl")
    metrics={}
    for label, inputs in (("pilot",episode["PO01p"]),("fit",episode["PO01d"]),("hold",episode["PO01d"])):
        rows=[r for r in inputs if r["split"]==label]
        metrics[label]={"maps_total":len(rows),"maps_with_states":sum(bool(r["states"]) for r in rows)}
        for tag in ("one","eight"):
            metrics[label][tag]=group_metric(rows,lambda s: int(s[tag]["success"]!=s["base"]["success"]))
            metrics[label][tag]["transitions"]={
                f"{a}_to_{b}":group_metric(rows,lambda s:int((s["base"]["success"],s[tag]["success"])==(a,b)))
                for a in (0,1) for b in (0,1)}
        metrics[label]["one_to_eight"]={
            f"{a}_to_{b}":sum((s["one"]["success"],s["eight"]["success"])==(a,b) for r in rows for s in r["states"])
            for a in (0,1) for b in (0,1)}
        for r in rows:
            assert len({s["step"] for s in r["states"]})==len(r["states"])
            for s in r["states"]:
                for tag in ("base","one","eight"):
                    t=s[tag]
                    assert t["steps"]==len(t["moves"]) and t["steps"]+s["step"]==t["terminal_step"]
                    assert t["reward"]==t["success"]-.0005*min(t["steps"],150)
            assert all(b["step"]-a["step"]>=8 for a,b in zip(r["states"],r["states"][1:]))
    groups=[{r["name"] for r in data if r["split"]==label} for data,label in
            ((episode["PO01p"],"pilot"),(episode["PO01d"],"fit"),(episode["PO01d"],"hold"))]
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
    held=[r for r in episode["PO01d"] if r["split"]=="hold"]
    heads=initial().eval()
    heads.load_state_dict(torch.load(RUNS/"PO02/final.pt",weights_only=True,map_location="cpu"))
    predictions=[]
    for r in held:
        for s in r["states"]:
            x=torch.tensor(s["features"],dtype=torch.float32)
            with torch.no_grad():
                values=torch.stack([h(x) for h in heads]).flatten()
            s["ensemble"]=float(values.mean())
            s["single"]=float(values[0])
            predictions.append(dict(name=r["name"],step=s["step"],truth=s["eight"]["reward"]-s["base"]["reward"],
                                    models=values.tolist(),mean=s["ensemble"]))
    quality={}
    quality["zero_effect_mse_descriptive"]=group_metric(held,lambda s:(s["eight"]["reward"]-s["base"]["reward"])**2)
    quality["different_decisions"]=group_metric(held,lambda s:int((s["single"]>THRESHOLD)!=(s["ensemble"]>THRESHOLD)))
    for method in ("single","ensemble"):
        quality[method]=dict(mse=group_metric(held,lambda s:(s[method]-s["eight"]["reward"]+s["base"]["reward"])**2),
                             positive_fraction=group_metric(held,lambda s:int(s[method]>THRESHOLD)),
                             selected_gain=group_metric(held,lambda s:s["eight"]["reward"]-s["base"]["reward"] if s[method]>THRESHOLD else None))
    diag=episode["PO05"]
    indexed={(r["name"],s["step"]):s for r in held for s in r["states"]}
    assert {(r["name"],s["step"]) for r in diag for s in r["states"]}==set(indexed)
    for r in diag:
        for s in r["states"]:
            ref=indexed[r["name"],s["step"]]
            assert bool(ref["ensemble"]>THRESHOLD)==s["picked_c"]
            assert s["committed"]==(ref["eight"] if s["picked_c"] else ref["base"])
    execution={}
    for arm in ("committed","limited","full"):
        for which in ("all","recommended_C"):
            execution[f"{arm}_{which}"]=group_metric(diag,lambda s:s[arm]["reward"]-s["base"]["reward"]
                if which=="all" or s["picked_c"] else None)
    execution["diverged_by_8"]=group_metric(diag,lambda s:int(s["first_divergence"] is not None))
    execution["diverged_by_8_selected_C"]=group_metric(diag,
        lambda s:int(s["first_divergence"] is not None) if s["picked_c"] else None)
    dev={}
    pairs={}
    for phase in ("PO00","PO03","PO04"):
        rows=episode[phase]
        dev[phase]=dict(success=sum(r["success"] for r in rows),terminal=dict(Counter(r["status"] for r in rows)),
                        families={f:sum(r["success"] for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})},
                        different_proposals=sum(sum(a!=b for a,b in zip(r["g"],r["c"],strict=True)) for r in rows),
                        changes=sum(r["selected"].count("1") for r in rows),
                        changed_maps=sum("1" in r["selected"] for r in rows))
        for r in rows:
            assert all(a==(c if u=="1" else g) for a,g,c,u in zip(r["moves"],r["g"],r["c"],r["selected"],strict=True))
    for a,b in (("PO00","PO03"),("PO00","PO04"),("PO04","PO03")):
        pairs[f"{a}_{b}"]=contrast({r["name"]:r for r in episode[a]},{r["name"]:r for r in episode[b]})
    result=dict(runs=res,signal=metrics,held_quality=quality,execution=execution,dev=dev,pairs=pairs,
                weights=sha(RUNS/"PO02/final.pt"))
    save(HERE/"predictions.json",predictions)
    save(HERE/"results.json",result)
    print({k:v["success"] for k,v in dev.items()})


if __name__=="__main__":
    main()
