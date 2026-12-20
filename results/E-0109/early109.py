"""Independent 680 cutoff. Hold the original teacher, E106 material and auxiliary winners fixed in the tape-only controls."""
from inventory109 import *
EARLY=K/"early"
def main():
    setup()
    from protocol import course
    train=train_rows()
    archived,_=baseline()
    cuts=archived["prefixes"]
    repl={q["branch"]:tag for tag,q in selected.items() if q["branch"] in cuts}
    check(len(repl)==11 and all(q["branch"] in repl or not q["service"] for q in selected.values()),"Early")
    spec=dict(driver=digest(Path(__file__)),archive=digest(SEAL),data=digest(SUP/"seal.json"),seeds={},
           rule="Shortest observed success per train identity. Ties on commands broken by original provenance order.")
    modes=["hist","only-old","only-new","old","new","teachers-old","teachers-new"]
    start={k:initial("new" if k=="new" else "hist") for k in modes}
    for a in ("old","new"):
        spec["seeds"][a]={v:digest(BR/(v+"-"+a)/"closed.json") for v in repl.values()}
    reg=bind(EARLY/"registration.json",spec)
    def accept(targets,t,r,loc):
        if not r["success"]:return
        for key in targets:
            prev=start[key].get(t)
            if prev is None or (r["steps"],r["commands"])<(prev["record"]["steps"],prev["record"]["commands"]):
                start[key][t]=dict(record=r,origin=loc)
    for k,c in sorted(cuts.items()):
        corrected=k in ("grpo-g4-grpo-s95002-family-fixed","grpo-g4-grpo-s95002-family-fixed-r2")
        targets=[z for z in modes if (k not in repl or z in ("hist","teachers-old","teachers-new")) and not (z=="new" and corrected)]
        scans=[(targets,support(F/"runs"/k/"groups.jsonl").open("rb"),c["groups"],c["prefix"])]
        if k in repl:
            for a in ("old","new"):
                tag=repl[k]
                root=BR/(tag+"-"+a)
                p=read(root/"closed.json")["points"][str(sup()["cut"][k]["budget"])]
                check(read(K/"checked"/(root.name+".json"))["end"]==digest(root/"closed.json"),"Replay")
                scans.append(([a,"only-"+a],tape(root),p["end"]["groups"],p["prefix"]))
        if corrected:scans.append((["new"],tape(G/"A"),c["groups"],None))
        for keys,stream,n,sha0 in scans:
            h=hashlib.sha256()
            for i,raw in enumerate(itertools.islice(stream,n),1):
                h.update(raw)
                row=json.loads(raw)
                t=row["task"]
                if t not in train:continue
                for j,v in enumerate(row["rides"]):accept(keys,t,v,[k,i,j])
            stream.close()
            check(n==i and (not sha0 or h.hexdigest()==sha0),"Tape")
    for a,targets in (("hist",["hist","only-old","only-new"]),("old",["old","teachers-old"]),("new",["new","teachers-new"])):
        root=K/"first"/a
        proofs=read(root/"result.json")["files"]
        for t in sorted(train):
            q=read(filesame(root/"tasks"/(t+".json"),proofs[t]))
            r=q["base"]["new"]
            for i,v in enumerate([r["greedy"],*r["sampled"]]):accept(targets,t,v,["sampled34",i])
            for side in ("old","new"):
                for i,v in enumerate(q["case"][side]):accept(targets,t,v["record"],["switched",side,i])
    check({t:z["record"]["commands"] for t,z in start["hist"].items()}=={t:z["record"]["commands"] for t,z in archived["best"].items()},"680")
    links={}
    for t,z in archived["best"].items():
        if z["source"]!="online" or z["locator"][0] not in repl:continue
        d=read(support(F/"service-achieved-goals/train"/(t+".json")))
        used=[(i,k) for i,pair in enumerate(d["pairs"]) for k in ("safe","hard") if pair[k]["source_index"]==9]
        if used:links[t]=dict(tag=repl[z["locator"][0]],positions=used)
    results={}
    for key in modes:
        vals={t:z["record"]["commands"] for t,z in start[key].items()}
        x=diff(start["hist"],start[key])
        linked=[t for t in links if t in x["different_commands"] or t in x["lost"]]
        for t in set(x["different_commands"]+x["gained"]):check_record(course,train[t],start[key][t]["record"])
        results[key]=dict(maps=len(vals),changes=x,linked=linked,sha=sha(pack(vals)))
        print(key,len(vals),len(x["gained"]),len(x["lost"]),len(x["different_commands"]),len(linked),flush=True)
    bind(EARLY/"result.json",dict(registration=reg,links=links,arms=results))
if __name__=="__main__":main()
