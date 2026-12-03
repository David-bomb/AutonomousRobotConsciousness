"""Freeze only registered native checkpoints and compare each map including all commands."""
from collections import Counter
from run import R,D,OUT,source,sha,read,save,rows

def handoff():
    selected=read("CT03-selected.json")
    def desc(p):return dict(path=str(p),sha256=sha(p))
    runtime=[D/k for k in ("tree.cpp","tree.dll","metric_panel.py","solver.cpp","solver.dll","proposals.py","guard_base.py","direction_base.py","route_base.py")]
    runtime.extend([R/"results/E-0018/policy.py",*[R/"maze"/(s+".py") for s in ("environment","levels","grid","interface","memory")]])
    m=dict(phase="CT05",selected=selected,module=desc(D/"policy_impl.py"),weights=desc(OUT/"frozen.pt"),
           dependencies=[desc(p) for p in runtime],input=desc(source("dev")),reference=desc(OUT/(selected["tag"]+"-dev.jsonl")),
           score=desc(OUT/(selected["tag"]+"-score.json")),source_banks=read("split-sha.json"),
           import_roots=[str(D),str(R/"results/E-0018"),str(R)],threads=1,device="cpu",seed=0,
           entry="policy_impl.load_policy(weights_path)(BlindView.observe(env.view))",
           inference="100 complete E18-dev episodes, fresh native env and actor per map. Compare all commands, statuses, lengths, service counts.")
    assert selected["sha256"]==m["weights"]["sha256"]
    save("CT05-handoff.json",m)
def summarize():
    final=read("CT03-selected.json")["tag"];sl=read("CT02-selected.json")["tag"]
    tags=["CT00-contingent","CT00-open","CT02-g50","CT02-g100","CT03p-u02","CT03-u08","CT03-u16","CT04-open"]
    data={t:{r["name"]:r for r in rows(OUT/(t+"-dev.jsonl"))} for t in tags}
    scores={t:read(t+"-score.json") for t in tags}
    def pair(control,test):
        a,b=data[control],data[test]
        assert a.keys()==b.keys() and len(a)==100
        return dict(control=control,test=test,gains=[n for n in a if b[n]["success"]>a[n]["success"]],
                    losses=[n for n in a if b[n]["success"]<a[n]["success"]],changed_first=[n for n in a if b[n]["moves"][:1]!=a[n]["moves"][:1]],
                    changed_commands=[n for n in a if b[n]["moves"]!=a[n]["moves"]])
    train=rows(OUT/"CT03p-train.jsonl")+rows(OUT/"CT03-train.jsonl")
    assert len({r["name"] for r in train})==len(train)==256
    assert all(r["bank"]==r["control"]["bank"]=="T01" and r["name"]==r["control"]["name"] and r["steps"]==len(r["moves"]) and r["control"]["steps"]==len(r["control"]["moves"]) for r in train)
    save("comparison.json",dict(selected=final,supervised=sl,scores=scores,
        train=dict(pairs=len(train),sampled=sum(r["success"] for r in train),control=sum(r["control"]["success"] for r in train),
                   gains=sum(r["success"]>r["control"]["success"] for r in train),losses=sum(r["success"]<r["control"]["success"] for r in train)),
        paired=[pair("CT00-open","CT00-contingent"),*[pair(k,final) for k in ("CT00-contingent",sl,"CT04-open")]]))
