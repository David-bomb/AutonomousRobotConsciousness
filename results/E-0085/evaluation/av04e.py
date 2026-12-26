"""Общие открытые маршруты, выбор b и сравнение рукавов без новых поездок."""
from audit85 import BR,HERE,ROOT,DEV,sha,get,rows,write
from collections import Counter

def metrics(path):
    data=rows(path);cases=rows(DEV)
    assert len(data)==100 and {r["name"] for r in data}=={r["name"] for r in cases}
    for r in data:
        assert r["steps"]==len(r["moves"]) and (r["status"]=="SUCCESS")==r["success"]
    return dict(success=sum(r["success"] for r in data),win_steps=sum(r["success"]*r["steps"] for r in data),
                steps=sum(r["steps"] for r in data),sha256=sha(path),families={
                  f:sum(r["success"] for r in data if r["family"]==f) for f in sorted({r["family"] for r in data})})

def compare(p,q):
    old={r["name"]:r for r in rows(p)};new={r["name"]:r for r in rows(q)}
    assert old.keys()==new.keys()
    return dict(gained=sorted(k for k in old if new[k]["success"]>old[k]["success"]),
                lost=sorted(k for k in old if new[k]["success"]<old[k]["success"]),
                changed=sum(old[k]["moves"]!=new[k]["moves"] for k in old))

def first_changes(before,after):
    baseline={row["name"]:row["moves"] for row in rows(before)}
    differences=[]
    for row in rows(after):
        old=baseline[row["name"]]
        new=row["moves"]
        if old==new:
            continue
        # Штатные начальные условия и общий префикс приводят к одной физической позиции.
        index=next(i for i,(a,b) in enumerate(zip(old,new)) if a!=b)
        differences.append(dict(name=row["name"],common_steps=index,before=int(old[index]),
                                after=int(new[index])))
    return differences

def main():
    import sys
    stage,=sys.argv[1:]
    exp=BR/"runs"
    base=exp/"AP00r/before.jsonl";random=exp/"AP04r/random.jsonl"
    original=ROOT/"results/E-0041/runs/Y05/rl-10.jsonl"
    assert sha(original)=="e897d69935a7a3b3286bbb6e545d7c05d86dc3a8cac22e145e9fabe6ea84a6f5"
    old={r["name"]:r for r in rows(original)}
    for r in rows(base):
        assert all(r[k]==old[r["name"]][k] for k in ("name","family","moves","status","steps","success"))
    prepared=exp/"AP04"
    bstats={b:metrics(prepared/f"joint-{b:02d}.jsonl") for b in (0,30,45)}
    b=min(bstats,key=lambda n:(-bstats[n]["success"],bstats[n]["win_steps"],n))
    assert abs(get(prepared/"selection.json")["base_mass"]*100-b)<1e-5
    pw=prepared/f"joint-{b:02d}.jsonl"
    seed30=prepared/"joint-30.jsonl"
    ready=dict(by_mass=bstats,selected_mass=b/100,baseline=metrics(base),random=metrics(random),
        teacher_at_same_b=compare(random,seed30),prepared_vs_base=compare(base,pw),
        joint_vs_independent=compare(prepared/"independent.jsonl",pw),
        joint_vs_single=compare(prepared/"single.jsonl",pw))
    if stage=="prepared":
        write(HERE/"AV04e-AP04.json",ready)
        print("AV04e",stage,b)
        return
    if stage!="after":
        raise ValueError(stage)
    selected={};allstats={}
    for mode in ("joint","independent"):
        folder=exp/f"AP06-{mode}"
        scores={u:metrics(folder/f"rl-{u:02d}.jsonl") for u in (12,24,48)}
        epoch=min(scores,key=lambda u:(-scores[u]["success"],scores[u]["win_steps"],u))
        assert get(folder/"selection.json")["update"]==epoch
        assert sha(folder/"frozen.pt")==sha(exp/f"AP05t-{mode}/rl-{epoch:02d}.pt")
        selected[mode]=folder/f"rl-{epoch:02d}.jsonl"
        allstats[mode]=dict(snapshots=scores,selected=epoch,selected_sha=sha(folder/"frozen.pt"))
    j=selected["joint"]
    ready.update(after=allstats,rl_vs_prepared=compare(pw,j),rl_vs_base=compare(base,j),
                 rl_vs_independent=compare(selected["independent"],j),
                 rl_first_command_changes=first_changes(pw,j))
    write(HERE/"AV04e-AP06.json",ready)
    print("AV04e",stage,allstats)
if __name__=="__main__":
    main()

