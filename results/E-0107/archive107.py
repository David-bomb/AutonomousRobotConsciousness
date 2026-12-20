"""Capture the two offline studies and dependencies before any fitting. Writes only a new local archive."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from datetime import datetime,timezone

H=Path(__file__).resolve().parent
R=H.parent
D=R.parent
G=R/"E-0106"
F=R/"E-0103"
N=F/"elite-initialization"
Q=F/"achieved-elite"
DONOR=F/"runs/grpo-g4-grpo-s95002-retry-16-groups/131072"
OUT=H/"archive-v1"
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(p.read_bytes())
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()
def pack(data):return json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
def name(p):return p.relative_to(D).as_posix()
def guard(event,args):
    if event not in ("open","os.rename","os.mkdir","os.remove","os.rmdir","os.listdir","os.scandir"):return
    for target in args[:2] if event=="os.rename" else args[:1]:
        if not isinstance(target,(str,bytes)):continue
        p=Path(os.path.abspath(os.fsdecode(target)))
        if not p.is_relative_to(D):continue
        key=p.as_posix().lower()+"/"
        if any(s in key for s in ("/maze/datasets/","validation-100","diverse-100","owner-test","/e-0020/","/official/","/validation/","/e-0102/result.json","/e-0102/verification.json")):
            raise PermissionError(key)
        write=event not in ("open","os.listdir","os.scandir") or (event=="open" and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if write and (not p.is_relative_to(H) or (__name__!="__main__" and p.is_relative_to(OUT))): raise PermissionError(key)
sys.dont_write_bytecode=True
sys.addaudithook(guard)

def capture():
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(R/"E-0105"))
    from cuda_profile import fingerprint
    check(not OUT.exists(),"Existing archive")
    lineage=read(F/"review-20261216/lineage.json")["weights"]
    ref=read(G/"archive-v1/manifest.json")["files"]
    sealed=read(G/"complete.json")["hashes"]
    keep={Path(__file__).resolve(),G/"complete.json",G/"archive-v1/manifest.json",G/"archive-v1/seal.json",
          G/"assess-inputs.zip",G/"verification.json",G/"material/baseline.json",G/"registration.json",
          R/"E-0018/data/dev.jsonl",F/"review-20261216/lineage.json",F/"phase-code-revision.json",
          F/"registration.json",F/"family-frontier/train.json",F/"family-frontier/registration.json",
          F/"train-pools.json",F/"runs/grpo-g4-grpo-s95002-family-fixed-r2/groups.jsonl",R/"E-0105/registration.json"}
    keep.update(G.glob("*.py"))
    keep.update((G/"material/confirmed").glob("*.json"))
    for d in (F/"native-exposure",F/"achieved-goals"):keep.update(d.glob("*.json"))
    keep.update(D/k for k in ref if k.endswith(".py"))
    keep.update(F/f for f in ("elite_initializer.py","elite_data.py","achieved_elite.py","achieved_elite_data.py",
        "rotation_probe.py","check_elite.py","check_achieved_elite.py","native_suffix_probe.py"))
    for p in (N,Q):
        keep.update(p.glob("*.json"))
        keep.update((p/"data").glob("*.json"))
        keep.update((p/"data").glob("*.npz"))
        data=read(p/"data.json")
        check(data["registration"]==digest(p/"data-registration.json"),"Data binding")
        for i,v in enumerate(data["shards"]):
            s=p/"data"/f"{i:02d}.npz"
            check(digest(s)==v["sha"] and read(s.with_suffix(".json"))==v,"Shard "+name(s))
    for k in ("D25","W28","A26"):
        p=D/lineage[k]["path"]
        check(digest(p)==lineage[k]["sha256"],k)
    for n in ("weights.pt","config.json","summary.json","dev/rides.json","dev/plan.json","dev/result.json"):
        keep.add(DONOR/n)
    w=read(N/"registration.json")
    a=read(Q/"registration.json")
    check(digest(DONOR/"weights.pt")==w["initial_warm"] and w["data"]==digest(N/"data.json"),"D25")
    check(a["start_state"]==digest(N/"models/warm/state.pt") and a["start_weights"]==digest(N/"models/warm/8192/weights.pt"),"A starter")
    entries={}
    for tag,root,reg in (("W28",N/"models/warm",N/"registration.json"),
                         ("A26",Q/"achieved-more/models/warm",Q/"achieved-more/registration.json"),
                         ("native-more",Q/"native-more/models/warm",Q/"native-more/registration.json")):
        keep.add(reg)
        p=root/"state.pt"
        keep.add(p)
        with zipfile.ZipFile(p) as z:check(z.testzip() is None,name(p))
        state=torch.load(p,map_location="cpu",weights_only=True)
        last=state["step"]
        check(state["registration"]==digest(reg) and state["arm"]=="warm" and len(state["adam"]["state"])==10,"State")
        check(all(int(v["step"])==last for v in state["adam"]["state"].values()),"Adam")
        snaps={}
        for folder in sorted(root.iterdir()):
            if not folder.name.isdecimal():continue
            for n in ("weights.pt","config.json","summary.json","dev/rides.json","dev/plan.json","dev/result.json"):
                keep.add(folder/n)
            c=read(folder/"config.json")
            s=read(folder/"summary.json")
            step=int(folder.name)
            check(s["step"]==step==c["budget"] and c["registration"]==digest(reg) and s["config"]==c and
                s["weights"]==digest(folder/"weights.pt") and read(folder/"dev/plan.json")["weights"]==s["weights"],"Budget")
            fixed=torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"]
            if last==step:check(all(torch.equal(t,state["net"][k]) for k,t in fixed.items()),"Final net")
            snaps[step]=dict(path=name(folder),weights=s["weights"],tensors=fingerprint(fixed),config=digest(folder/"config.json"),
                             dev=s["dev"],matching_state=name(p) if step==last else None)
        check(sorted(snaps)==(w["steps"] if tag=="W28" else a["first_cumulative_updates"]+a["extra_cumulative_updates"]),"Missing budgets")
        entries[tag]=dict(registration=name(reg),snapshots=snaps,state=name(p),state_step=last,state_sha=digest(p),
            components={k:fingerprint(state[k]) for k in ("net","adam","rng","step","sum_loss")},
            caveat="No evidence for a resumable state at any other step. Historical global RNG not recorded.")
    for p in keep:
        check(p.is_file(),name(p))
        if name(p) in ref:check(digest(p)==ref[name(p)]["sha256"],"Old source changed "+name(p))
        if p.is_relative_to(G) and p.relative_to(G).as_posix() in sealed:
            check(digest(p)==sealed[p.relative_to(G).as_posix()],"E106 changed "+name(p))
    commit=read(F/"phase-code-revision.json")["original_commit"]
    historical={}
    for key,h in (("elite_initializer.py",w["driver"]),("pooled_groups.py",w["code"]["pooled_groups.py"])):
        old=subprocess.check_output(["git","-C",str(D),"show",commit+":"+name(F/key)],env=dict(os.environ,GIT_NO_LAZY_FETCH="1"))
        check(sha(old)==h,"Revision "+key)
        historical["registered/"+key]=old
    check(sha(historical["registered/elite_initializer.py"])==a["preparer"] and a["driver"]==digest(F/"achieved_elite.py"),"A script")
    check(w["code"]["elite_data.py"]==digest(F/"elite_data.py") and read(Q/"data-registration.json")["code"]==digest(F/"achieved_elite_data.py"),"Packing code")
    manifest=dict(utc=datetime.now(timezone.utc).isoformat(),root=str(D),study="E-0107",seed=w["seed"],
        source_commit=commit,donor=dict(folder=name(DONOR),threshold=131072,commands=read(DONOR/"summary.json")["commands"],
                  sha256=w["initial_warm"],fresh_Adam=True),
        historical=entries,data=dict(native=digest(N/"data.json"),achieved=digest(Q/"data.json"),
                replacement=read(G/"material/confirmed/impact.json")["equal_groups_achieved"]),
        files={name(p):dict(sha256=digest(p),size=p.stat().st_size) for p in sorted(keep)},
        git_blobs={k:dict(origin=commit+":"+name(F/Path(k).name),sha256=sha(v)) for k,v in historical.items()})
    OUT.mkdir()
    zpath=OUT/"before-w28-a26.zip"
    meta=pack(manifest)
    with zipfile.ZipFile(zpath,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in sorted(keep):z.write(p,name(p))
        for k,b in historical.items():z.writestr(k,b)
        z.writestr("manifest.json",meta)
    with (OUT/"manifest.json").open("xb") as f:f.write(meta)
    report=verify()
    with (OUT/"seal.json").open("xb") as f:f.write(pack(report))
    print(report,flush=True)

def verify():
    m=read(OUT/"manifest.json")
    za=OUT/"before-w28-a26.zip"
    seal=dict(archive=digest(za),manifest=digest(OUT/"manifest.json"),files=len(m["files"]),git_blobs=len(m["git_blobs"]),bytes=za.stat().st_size)
    with zipfile.ZipFile(za) as z:
        check(len(z.namelist())==1+seal["files"]+seal["git_blobs"] and sha(z.read("manifest.json"))==seal["manifest"],"Manifest")
        for k,v in m["files"].items():check(sha(z.read(k))==v["sha256"]==digest(D/k),k)
        for k,v in m["git_blobs"].items():check(sha(z.read(k))==v["sha256"],k)
    if (OUT/"seal.json").exists():check(read(OUT/"seal.json")==seal,"Changed seal")
    return seal

if __name__=="__main__":
    if sys.argv[1:]==["--verify"]:print(verify())
    else:capture()
