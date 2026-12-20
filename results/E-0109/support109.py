"""Separate pre-fit training-only bank references and eligible auxiliary inputs."""
from verified109 import *
from datetime import datetime,timezone
def main():
    files=set()
    early=F/"native-archive-256"
    later=F/"service-cut-native-bank"
    bank=read(later/"result.json")
    roots=read(F/"through-service-course-frozen-verification.json")["results"]
    cut={}
    for x in roots:cut[x["branch"]]=max(x["budget"],cut.get(x["branch"],0))
    check(set(cut)==set(bank["prefixes"]),"Coverage")
    pts={}
    for k,b in sorted(cut.items()):
        root=F/"runs"/k
        p=root/str(b)
        s=read(p/"summary.json")
        h=hashlib.sha256()
        with (root/"groups.jsonl").open("rb") as f:
            for i in range(s["groups"]):h.update(f.readline())
        check(h.hexdigest()==bank["prefixes"][k],k)
        pts[k]=dict(budget=b,groups=s["groups"],commands=s["commands"],updates=s["updates"],prefix=h.hexdigest(),weights=s["weights"])
        files.update([root/"groups.jsonl",p/"summary.json",p/"config.json"])
        if any(q in k for q in ["goal-count-","service-reached-hard","own-achieved-more","peak-rate-half","service-pos-","long-achiev"]):
            if (root/"state.pt").exists():files.add(root/"state.pt")
            for cfg in root.glob("*/config.json"):
                d=cfg.parent
                files.update(d/t for t in ("summary.json","weights.pt","config.json","dev/rides.json","dev/plan.json") if (d/t).is_file())
    for z in ("native-exposure/success-inventory.json","orientation-exploration/expansion-result.json","leader-reexploration/complete.json",
        "through-leader-family-verification.json","through-service-course-frozen-verification.json","iterated-native/banks.json",
        "achieved-prefix-release/result.json","second-observed-reversal/result.json","observed-eight-actions/result.json","achieved-prefix-native/result.json",
        "service-specialists/result.json","service-source-transfer/screen.json","service-achieved-goals/inventory.json",
        "service-achieved-goals/registration.json","service-goal-holdout/train.json","service-goal-holdout/training-registration.json",
        "achieved-continuation/parent-state.pt","achieved-continuation/parent-groups.jsonl"):
        files.add(F/z)
    for t,h in read(F/"achieved-prefix-release/result.json")["files"].items():files.add(filesame(F/"achieved-prefix-release/cases"/(t+".json"),h))
    for k in read(F/"service-specialists/result.json")["summaries"]:files.update((F/"service-specialists"/k/"train").glob("*.json"))
    for folder in (F/"service-source-transfer/candidates").glob("*/*"):
        if folder.name in ("fit","selection"):files.update(folder.glob("*.json"))
    for t in ("achieved-goal-diversity","service-positive-preparation","achieved-elite","achieved-continuation","achieved34-rollout"):
        folder=F/t
        files.update(folder.glob("*.json"))
        files.update(folder.glob("cases/*.json"))
        files.update(folder.glob("shards/*.npz"))
        files.update(folder.glob("data/*.npz"))
        files.update(folder.glob("*/registration.json"))
        for r in folder.glob("*/models/warm"):
            files.add(r/"state.pt")
            for p in r.glob("*/config.json"):
                files.update(p.parent/k for k in ("config.json","summary.json","weights.pt","dev/rides.json","dev/plan.json"))
    files.update((F/"service-achieved-goals/train").glob("*.json"))
    for s in ("achieved_diversity_pack","achieved_diversity_training","achieved_goal_diversity","achieved_elite","achieved_continuation",
        "service_achieved_goals","service_goal_course","service_goal_holdout","service_positive_pack","service_positive_preparation",
        "detour_order_course","leader_reexplore","iterated_native_data","family_report","repeated_ride_data","achieved_prefix_release","second_observed_reversal"):
        files.add(F/(s+".py"))
    files.update(H/"runs"/arm/"generations"/b/c for arm in ("W-old","W-new")
        for b in [max(z.name for z in (H/"runs"/arm/"generations").iterdir())] for c in ("COMMIT","receipt.json","state.pt"))
    files.add(N/"models/warm/state.pt")
    files.add(Path(__file__).resolve())
    missing=[name(p) for p in files if not p.is_file()]
    check(not missing,missing)
    outer=K/"support-v1"
    outer.mkdir(exist_ok=True)
    records={name(p):digest(p) for p in sorted(files)}
    m=dict(utc=datetime.now(timezone.utc).isoformat(),main=digest(SEAL),files=records,cut=pts,
        scope="Authenticated training tapes through 345 cutoff. Unchanged paths are fixed candidates only, not additional fits.")
    path=outer/"sources.zip"
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(files):z.write(p,name(p))
        z.writestr("manifest.json",pack(m))
    bind(outer/"manifest.json",m)
    with zipfile.ZipFile(path) as z:
        check(z.read("manifest.json")==pack(m),"Inventory")
        for k,h in records.items():check(sha(z.read(k))==h==digest(D/k),k)
    seal=dict(archive=digest(path),manifest=digest(outer/"manifest.json"),files=len(records),bytes=path.stat().st_size)
    print(seal,flush=True)
    bind(outer/"seal.json",seal)
if __name__=="__main__":main()
