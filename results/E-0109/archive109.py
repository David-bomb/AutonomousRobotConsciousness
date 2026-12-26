from safe109 import *
from datetime import datetime,timezone
import random

class Saved:
    pass

def oldstate(p):
    import torch
    names=torch.serialization.get_unsafe_globals_in_checkpoint(p)
    classes=[s for s in names if s not in ("random.Random","builtins.set")]
    check(all(s in ("leader_family.NativeFamilySchedule","achieved34_rollout_pool.NewFrontier",
        "decision_course.DecisionSchedule","retry_course.RetrySchedule") for s in classes),str(names))
    with torch.serialization.safe_globals([random.Random,set]+[(Saved,s) for s in classes]):
        return frozen(p)
def verify():
    m=read(MOUNT/"manifest.json")
    zipfile_path=MOUNT/"before.zip"
    seal=dict(archive=digest(zipfile_path),manifest=digest(MOUNT/"manifest.json"),bytes=zipfile_path.stat().st_size,
              files=len(m["files"]),code=len(m["code"]))
    with zipfile.ZipFile(zipfile_path) as z:
        check(len(z.namelist())==1+seal["files"]+seal["code"] and z.read("manifest.json")==pack(m),"Inventory")
        for k,r in m["files"].items():check(sha(z.read(k))==r["sha"]==digest(D/k),k)
        for k,h in m["code"].items():check(sha(z.read("registered/"+k))==h,k)
    bind(MOUNT/"seal.json",seal)
    print(seal,flush=True)
def main():
    torch=setup()
    files={Path(__file__).resolve(),K/"safe109.py",line,DEV,V,F/"train-pools.json",G/"generations.py",E/"cuda_profile.py",
        H/"complete.json",I/"complete.json",G/"complete.json",I/"archive-v1/manifest.json",I/"archive-v1/seal.json"}
    old=read(filesame(I/"complete.json","105c983b8e144735a69da54352453fb358250269ff562c56719fdc012b937c00"))
    for s,h in old["hashes"].items():filesame(I/s,h)
    orig=read(I/"archive-v1/manifest.json")
    files.update(D/k for k in orig["files"] if k.endswith(".py"))
    files.update(I.glob('*.json'))
    files.update(I.glob('*.py'))
    files.update(K.glob("sources-before/*.py"))
    with zipfile.ZipFile(filesame(I/"archive-v1/before-online.zip",old["before"]["archive"])) as z:
        code={k.split("/")[-1]:z.read(k) for k in orig["code"]}
    code.update({p.name:p.read_bytes() for p in (K/"sources-before").glob("*.py")})
    check(sha(code["elite_budget_checkpoint.py"])==read(S/"registration.json")["trainer"] and
        sha(code["own_grpo_transfer.py"])==read(Y/"training-registration.json")["transfer"],"Registered transfers")
    for x in """leader_frontier teacher_fork_probe orientation_exploration leader_family achieved34_train
        achieved34_rollout_pool archive_achieved_peak paired_policy_suffix paired_policy_data paired_policy_student
        paired_orientation_audit paired_orientation_student second_policy_decisions orientation37_sources orientation37_transfer
        rotation_probe side_passage_student side_passage_native_decisions side_passage_transfer_probe observed_side_passages
        side_passage_first_choice retry_candidates train_policy_drift service_cut_native_bank refresh_native_inventory
        action_returns decision_course achieved_inventory frontier_data remaining_native_rollouts reverse_native_expansion
        repeated_ride_training own_grpo_transfer elite_budget_checkpoint retry_course objectives protocol measure night
        service_specialists""".split():
        files.add(F/(x+".py"))
    for home in (C,B,P,Y,O,U,S,J,N,F/"paired-orientation-audit",F/"achieved34-rollout",F/"orientation37-sources",
          F/"achieved-goals",F/"native-archive-256",F/"service-cut-native-bank",F/"side-passage-transfer-probe",
          F/"remaining-native-rollouts",F/"reverse-native-expansion",F/"reverse-unreached-exploration",F/"greedy-retry"):
        files.update(p for p in home.glob("*.json") if "held" not in p.name and "probe" not in p.name)
    files.update(F/"action-returns"/k for k in ("training-registration.json","training-cases.json","check-v2.json"))
    files.update([F/"service-specialists/registration.json",F/"observed-side-passages/registration.json",
                  F/"registration.json",F/"greedy-retry/decisions/uniform-diagnostic.json",S/"native-states.npz",
                  F/"runs/grpo-g4-grpo-s95002-family-fixed-r2/groups.jsonl",G/"material/confirmed/groups-relabeled.json",
                  G/"material/confirmed/groups-native.json",G/"material/confirmed/impact.json"])
    for f in (C/"calibration",B/"cases",P/"cases",Y/"shards",U/"cases",U/"shards",U/"oriented",J/"cases",
        F/"paired-orientation-audit/cases",F/"orientation37-sources/train",F/"service-specialists/candidate1/train",
        F/"side-passage-transfer-probe/train",F/"observed-side-passages/train",N/"data",
        H/"banks/native-new",H/"banks/native-old",H/"banks/goal-new",H/"banks/goal-old"):
        files.update(p for p in f.iterdir() if p.suffix in (".json",".npz"))
    for t in read(F/"reverse-native-expansion/data.json")["selected"]:
        files.add(F/"reverse-unreached-exploration/cases"/(t+".json"))
    for root in (F/"remaining-native-rollouts/cases",):
        files.update(root.rglob("*.json"))
    for folder in (G/"A/generations").iterdir():
        if (folder/"COMMIT").is_file():files.update(folder/k for k in ("receipt.json","COMMIT","groups.jsonl"))
    weights={}
    for k in ("B12","W28","A26","R28","R34","S37","H29","H33","X23","X32","S38"):
        p=filesame(path(k),W[k]["sha256"])
        files.add(p)
        weights[k]=W[k]
    for tag in ("R28","R34"):
        for arm in ARMS:
            p=teacher(tag,arm)
            root=p.parent
            files.update(root/k for k in ("weights.pt","dev/plan.json","dev/rides.json","dev/result.json"))
            if arm!="hist":
                b=read(I/"verified"/(tag+"-"+arm+".json"))["points"]["65536"]
                files.add(root/"binding.json")
                g=I/b["path"]
                files.update(g/t for t in ("state.pt","receipt.json","COMMIT","groups.jsonl"))
                check(b["key"]==read(root/"binding.json")["key"]==digest(g/"receipt.json"),"R input")
                check(all(torch.equal(t,frozen(g/"state.pt")["net"][n]) for n,t in frozen(p)["state"].items()),"Weights")
                weights[tag+"-"+arm]=dict(sha256=digest(p),path=name(p),parent=b["key"],state=b["state"],end=b["end"],budget=65536)
    sources={**{k:F/"runs"/t["branch"] for k,t in selected.items()},
             **{k:path(k).parent.parent for k in ("H33","H29","S37","S38","R28","R34")}}
    archive={}
    for k,root in sources.items():
        online=root.parent==F/"runs"
        for p in (root/"progress.json",root/"groups.jsonl",root/"state.pt",root.parent.parent/"registration.json"):
            if p.exists():files.add(p)
        state=oldstate(root/"state.pt")
        tape=(root/"groups.jsonl").read_bytes().splitlines(keepends=True) if online else None
        points={}
        for p in sorted(root.glob("*/summary.json")):
            home=p.parent
            b=int(home.name)
            s=read(p)
            h=read(home/"config.json")
            check(s["weights"]==digest(home/"weights.pt"),"Weight "+k)
            files.update(home/z for z in ("weights.pt","config.json","summary.json","dev/plan.json","dev/rides.json","dev/result.json"))
            rec=dict(config=h,weights=s["weights"],dev=s["dev"],budget=b)
            if online:
                prefix=b"".join(tape[:s["groups"]])
                a=json.loads(tape[s["groups"]-1])
                check(s["config"]==h["config"] and h["config"]["budget"]==b and
                    all(a[z]==s[z] for z in ("commands","updates")) and a["group"]==s["groups"],k)
                rec.update(groups=s["groups"],commands=s["commands"],updates=s["updates"],prefix=sha(prefix),bytes=len(prefix))
            else:
                check(h["budget"]==b and s["step"]==b,k)
                rec.update(updates=b)
            points[b]=rec
        end=points[max(points)]
        step=end["updates"]
        check(len(state["adam"]["state"])==10 and all(int(v["step"])==step for v in state["adam"]["state"].values()),"Adam "+k)
        check(all(torch.equal(v,state["net"][n]) for n,v in frozen(root/str(max(points))/"weights.pt")["state"].items()),"Network "+k)
        if online:
            check(all(state[z]==end[z] for z in ("updates","commands","groups")) and state["tape"]==end["bytes"],"Full state "+k)
            initial=end["config"]["initial"]
        else:
            check(state["step"]==step,"Prep")
            initial=W[W[k]["parent"]]["sha256"]
        used=int(selected[k]["recorded_cutoff"]) if k in selected else int(path(k).parent.name)
        if k in selected:
            x=selected[k]
            z=read(I/"witness.json")["cuts"]["703"][x["branch"]]
            check(points[used]["prefix"]==z["prefix"] and initial==W[x["donor"]]["sha256"],"Source "+k)
        archive[k]=dict(path=name(root),selected=used,initial=initial,points=points,full_at=max(points),
            state=digest(root/"state.pt"),adam=fingerprint(state["adam"]),net=fingerprint(state["net"]),rng=fingerprint(state["rng"]))
        print(k,used,max(points),step,flush=True)
    records={}
    for p in sorted(files):
        h=digest(p)
        if name(p) in orig["files"]:check(h==orig["files"][name(p)]["sha256"],name(p))
        if p.is_relative_to(H) and p.relative_to(H).as_posix() in read(H/"complete.json")["hashes"]:
            check(read(H/"complete.json")["hashes"][p.relative_to(H).as_posix()]==h,name(p))
        records[name(p)]=dict(sha=h,bytes=p.stat().st_size)
    data=dict(study="E-0109",utc=datetime.now(timezone.utc).isoformat(),root=str(D),files=records,branches=archive,
        code={k:sha(v) for k,v in code.items()},weights=weights,priority=selected,
        limits="Original weights every budget. Full historical Adam and sampler only at indicated full_at. Historical legacy checkpoints unverified for past resumes. Registered code from E-0108 and local 078883698. No closed splits.")
    MOUNT.mkdir(exist_ok=True)
    check(not (MOUNT/"before.zip").exists(),"Archive exists")
    with zipfile.ZipFile(MOUNT/"before.zip","x",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(files):z.write(p,name(p))
        for k,v in code.items():z.writestr("registered/"+k,v)
        z.writestr("manifest.json",pack(data))
    bind(MOUNT/"manifest.json",data)
    verify()
if __name__=="__main__":
    if "--verify" in sys.argv:verify()
    else:main()
