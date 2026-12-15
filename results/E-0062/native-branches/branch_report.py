"""Manifest and paired physical contrasts for the model trained on branch outcomes."""
from branch_run import HERE,P,DIP,OUT,read,save,rows,sha,source

def handoff():
    selected=read("CT07-selected.json")
    def desc(p):return dict(path=str(p),sha256=sha(p))
    runtime=[HERE/k for k in ("branch_checks.py","core62.py","tree.dll","metric_panel.py","solver.dll","proposals.py","guard_base.py","direction_base.py","route_base.py")]
    runtime.extend([P/"tree.cpp",P/"solver.cpp",DIP/"results/E-0018/policy.py",*[DIP/"maze"/(s+".py") for s in ("environment","levels","grid","interface","memory")]])
    m=dict(phase="CT09",selected=selected,module=desc(HERE/"policy_impl.py"),weights=desc(OUT/"branch-frozen.pt"),
           dependencies=[desc(p) for p in runtime],input=desc(source("dev")),reference=desc(OUT/(selected["tag"]+"-dev.jsonl")),
           score=desc(OUT/(selected["tag"]+"-score.json")),source_banks=read("CT06-split-sha.json"),
           import_roots=[str(HERE),str(DIP/"results/E-0018"),str(DIP)],threads=1,device="cpu",seed=0,
           entry="policy_impl.load_policy(weights_path)(BlindView.observe(env.view))",
           inference="100 complete E18-dev episodes, fresh native env and actor per map. Compare all commands, statuses, lengths, service counts.")
    assert selected["sha256"]==m["weights"]["sha256"]
    save("CT09-handoff.json",m)
def summarize():
    final=read("CT07-selected.json")["tag"];sl=read("CT06s-selected.json")["tag"]
    tags=["CT06s-before","CT06s-m30","CT06s-m10","CT07p-u02","CT07-u06","CT07-u12","CT08-open"]
    data={t:{r["name"]:r for r in rows(OUT/(t+"-dev.jsonl"))} for t in tags}
    scores={t:read(t+"-score.json") for t in tags}
    def pair(control):
        a,b=data[control],data[final];assert a.keys()==b.keys() and len(a)==100
        return dict(control=control,test=final,gains=[n for n in a if b[n]["success"]>a[n]["success"]],
                    losses=[n for n in a if b[n]["success"]<a[n]["success"]],changed_first=[n for n in a if b[n]["moves"][:1]!=a[n]["moves"][:1]],
                    changed_commands=[n for n in a if b[n]["moves"]!=a[n]["moves"]])
    train=rows(OUT/"CT07p-train.jsonl")+rows(OUT/"CT07-train.jsonl")
    assert len({r["name"] for r in train})==len(train)==192
    assert all(r["bank"]==r["control"]["bank"]=="T01" and r["name"]==r["control"]["name"] and r["steps"]==len(r["moves"]) and r["control"]["steps"]==len(r["control"]["moves"]) for r in train)
    save("branch-comparison.json",dict(selected=final,supervised=sl,scores=scores,
        train=dict(pairs=len(train),sampled=sum(r["success"] for r in train),control=sum(r["control"]["success"] for r in train),
                   gains=sum(r["success"]>r["control"]["success"] for r in train),losses=sum(r["success"]<r["control"]["success"] for r in train)),
        paired=[pair(k) for k in ("CT06s-before",sl,"CT08-open")]))
