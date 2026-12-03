"""Read the registered raw logs, produce paired results and a reproducible manifest."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def keyed(path):
    rows = read(path)
    by_name = {r["name"]:r for r in rows}
    assert len(by_name)==len(rows)==100
    return by_name


def compare(first, second):
    assert first.keys()==second.keys()
    cells = {"fail_fail":0,"fail_success":0,"success_fail":0,"success_success":0}
    discordant = []
    different = 0
    for name in sorted(first):
        a,b = first[name],second[name]
        assert a["family"] == b["family"]
        sa = "success" if a["success"] else "fail"
        sb = "success" if b["success"] else "fail"
        cells[f"{sa}_{sb}"] += 1
        if a["moves"]!=b["moves"]:
            different+=1
        if sa!=sb:
            i=next((i for i,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),
                   min(len(a["moves"]),len(b["moves"])))
            discordant.append(dict(name=name,family=a["family"],from_status=a["status"],
                                   to_status=b["status"],first_divergence=i+1))
    return dict(counts=cells,different_traces=different,discordant=discordant)


def main():
    selection = json.loads((RUNS/"N03/selected.json").read_text())
    tag = "rl-%02d" % selection["step"]
    stages = {"initial":keyed(RUNS/"N00/initial.jsonl"),"geometry":keyed(RUNS/"N02/geometry.jsonl"),
              "rl":keyed(RUNS/"N03"/(tag+".jsonl"))}
    base = keyed(HERE.parent/"itinerary/runs/I02/rl-08.jsonl")
    assert all(stages["initial"][n]["moves"]==base[n]["moves"] for n in base)
    by_family = {}
    for family in sorted({r["family"] for r in base.values()}):
        by_family[family] = [sum(r["success"] for r in cases.values() if r["family"]==family)
                             for cases in stages.values()]
    comparisons = {f"{a}_to_{b}":compare(stages[a],stages[b])
                   for a,b in (("initial","geometry"),("geometry","rl"),("initial","rl"))}
    open_counts = []
    for name in ["N00","N01","N02","N03"]:
        run = read(RUNS/name/"run.jsonl")
        assert run[-1]["status"] == "finished"
        open_counts.append(dict(stage=name,allocated=run[-1]["allocated"],reserved=run[-1]["reserved"]))
    brier = read(RUNS/"N01/brier.jsonl")
    selected_brier = json.loads((RUNS/"N01/selected.json").read_text())
    assert sha(RUNS/"N03/frozen.pt")==selection["weights"]
    assert sha(RUNS/"N01/geometry.pt")==selected_brier["weights"]
    report = dict(ordered_stages=list(stages),by_family=by_family,comparisons=comparisons,
                  selected_rl=selection,dev_rl_scores=read(RUNS/"N03/scores.jsonl"),
                  selected_geometry=selected_brier, brier_panel=brier[-1],gpu=open_counts)
    (HERE/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    outputs = [p for p in RUNS.rglob("*") if p.is_file()]
    sources = [*HERE.glob("*.py"), HERE/"hypothesis.md", HERE/"protocol.md", HERE/"results.json"]
    manifest = {p.relative_to(HERE).as_posix():sha(p) for p in sorted(outputs+sources)}
    manifest["../itinerary/policy_impl.py"] = sha(HERE.parent/"itinerary/policy_impl.py")
    manifest["../../E-0018/policy.py"] = sha(HERE.parents[1]/"E-0018/policy.py")
    (HERE/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Selected:",tag,selection["weights"])
    print("Family rows:",by_family)
    print("Stage transitions:", {k:(v["counts"],v["different_traces"]) for k,v in comparisons.items()})
    print("GPU:",open_counts)


if __name__ == "__main__":
    main()

