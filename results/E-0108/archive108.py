"""Read-only capture of R28/R34 before their independent repeats."""
import io
import json
import hashlib
import os
from pathlib import Path
import random
import sys
import zipfile
from datetime import datetime,timezone

I=Path(__file__).resolve().parent
R=I.parent
D=R.parent
F=R/"E-0103"
G=R/"E-0106"
H=R/"E-0107"
N=F/"elite-initialization"
Q=F/"achieved-elite"
PEAK=F/"achieved-continuation"
DATA=F/"greedy-retry"
ROOT=I/"archive-v1"
BR={"R28":F/"runs/grpo-g4-elite-warm-s95002-elite-transfer",
    "R34":F/"runs/grpo-g4-own-achieved-more-s95002-achieved-elite-transfer"}
PARENTS={"R28":N/"models/warm/8192","R34":Q/"achieved-more/models/warm/24576"}
STEPS={"R28":[16384,65536,131072],"R34":[4096,16384,65536,131072]}
ARMS=("archive","old","new")
DEV=R/"E-0018/data/dev.jsonl"
def check(ok,note):
    if not ok:raise ValueError(note)
def name(p):return p.relative_to(D).as_posix()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_bytes())
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
def guard(event,args):
    if event not in ("open","os.rename","os.mkdir","os.remove","os.rmdir","os.listdir","os.scandir"):return
    for target in args[:2] if event=="os.rename" else args[:1]:
        if not isinstance(target,(str,bytes)):continue
        p=Path(os.path.abspath(os.fsdecode(target)))
        if not p.is_relative_to(D):continue
        key=p.as_posix().lower()+"/"
        if any(s in key for s in ("/maze/datasets/","validation-100","diverse-100","owner-test","/e-0020/","/official/","/validation/","/e-0102/result.json","/e-0102/verification.json")):raise PermissionError(key)
        write=event not in ("open","os.listdir","os.scandir") or (event=="open" and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if write and (not p.is_relative_to(I) or (__name__!="__main__" and p.is_relative_to(ROOT))):raise PermissionError(key)
sys.dont_write_bytecode=True
sys.addaudithook(guard)
sys.path.insert(0,str(R/"E-0105"))

class Queue:
    pass

def old_state(p):
    import torch
    with zipfile.ZipFile(p) as z:check(z.testzip() is None,"CRC")
    with torch.serialization.safe_globals([(Queue,"retry_course.RetrySchedule"),random.Random,set]):
        return torch.load(p,weights_only=True,map_location="cpu")

def normalize(q):
    fields=vars(q).copy()
    fields["rng_select"]=q.rng_select.getstate()
    fields["rng"]={k:v.getstate() for k,v in q.rng.items()}
    fields["weak"]=sorted(q.weak)
    return fields

def parent(stage,kind):
    if kind=="archive":return PARENTS[stage]
    return H/"frozen"/(f"W-{kind}/8192" if stage=="R28" else f"A-{kind}-{kind}/24576")

def capture():
    import torch
    from cuda_profile import fingerprint
    torch.set_num_threads(1)
    check(not ROOT.exists(),"Archive already present")
    prev=read(H/"complete.json")
    check(digest(H/"complete.json")=="46ea37e4a80976c7ac3ea3fa36e68778f9b6b154921c4a7315f7fb34e9a3affb","E-0107 seal")
    roots=read(H/"archive-v1/manifest.json")["files"]
    tracked={Path(__file__).resolve(),DEV,G/"generations.py",G/"registration.json",G/"complete.json",H/"complete.json",
        H/"archive-v1/manifest.json",H/"archive-v1/seal.json",H/"registration.json",H/"actual.json",H/"references.json",
        H/"dependencies.json",H/"W-checked.json",H/"A-checked.json",H/"A-dev.json",H/"W-dev.json",
        F/"registration.json",F/"train-pools.json",F/"family-frontier/train.json",F/"family-frontier/registration.json",
        F/"pooled-groups/registration.json",F/"review-20261216/lineage.json",F/"phase-code-revision.json",
        F/"review-20261212/before/E-0103/night.py",F/"achieved_continuation.py",F/"archive_achieved_peak.py",
        DATA/"decisions/uniform-diagnostic.json",DATA/"registration.json",DATA/"training-registration.json",DATA/"candidates.json",
        N/"models/warm/state.pt",Q/"achieved-more/models/warm/state.pt",Q/"achieved-more/registration.json",
        R/"E-0102/scratch/b12/weights.pt"}
    tracked.update(D/k for k in roots if k.endswith(".py"))
    tracked.update(PEAK.glob("*.json"))
    for d in (N,Q):
        tracked.update(d/v for v in ("registration.json","nominations.json","complete.json","data.json","data-registration.json"))
    blobs={}
    prior_zip=H/"archive-v1/before-w28-a26.zip"
    check(digest(prior_zip)==prev["before"]["archive"],"Missing source archive")
    with zipfile.ZipFile(prior_zip) as z:
        for k in ("elite_initializer.py","pooled_groups.py"):
            blobs["registered/"+k]=z.read("registered/"+k)
    v1=(F/"implementation-family-course-v1/night.py").read_bytes().splitlines(keepends=True)
    v2=(F/"review-20261212/before/E-0103/night.py").read_bytes().splitlines(keepends=True)
    blobs["registered/night.py"]=b"".join(v2[:129]+v1[125:])
    rc=read(N/"registration.json")
    check(sha(blobs["registered/elite_initializer.py"])==rc["driver"],"Driver")
    for k,h in rc["code"].items():
        if "registered/"+k in blobs:check(sha(blobs["registered/"+k])==h,k)
        else:
            tracked.add(F/k)
            check(digest(F/k)==h,k)
    check(digest(F/"achieved_elite.py")==read(Q/"registration.json")["driver"],"A code")
    old_parent=read(PEAK/"parent-registration.json")
    check(digest(PEAK/"parent-state.pt")==old_parent["checkpoint"] and digest(PEAK/"parent-groups.jsonl")==old_parent["prefix"],"Peak")
    tracked.update([PEAK/"parent-state.pt",PEAK/"parent-groups.jsonl"])
    lineage=read(F/"review-20261216/lineage.json")["weights"]
    experiments={}
    sources={}
    for tag,root in BR.items():
        labels={}
        for arm in ARMS:
            p=parent(tag,arm)
            path=p/"weights.pt"
            net=torch.load(path,weights_only=True,map_location="cpu")["state"]
            tracked.update(p/j for j in ("weights.pt","dev/rides.json","dev/plan.json","dev/result.json"))
            item=dict(path=name(path),sha=digest(path),tensors=fingerprint(dict(net)),budget=int(p.name),init="network only, new Adam and RNG")
            if arm=="archive":
                tracked.update([p/"config.json",p/"summary.json"])
                check(item["sha"]==lineage["W28" if tag=="R28" else "A26"]["sha256"],"Archived donor")
            else:
                binding=read(p/"binding.json")
                tracked.add(p/"binding.json")
                label=p.parent.name
                block=read(H/(label[0]+"-checked.json"))["branches"][label]["budgets"][p.name]
                check(binding["key"]==block["key"] and binding["components"]==block["parts"],"Donor binding")
                location,=[m.parent for m in (H/"runs"/label/"generations").glob("*/COMMIT") if m.read_text()==binding["key"]]
                tracked.update(location/k for k in ("receipt.json","COMMIT","state.pt","draws.bin","loss.bin"))
                check(digest(location/"state.pt")==block["state"] and digest(location/"receipt.json")==block["key"],"Donor state")
                st=torch.load(location/"state.pt",map_location="cpu",weights_only=True)
                check(st["step"]==int(p.name) and all(torch.equal(net[k],v) for k,v in st["net"].items()) and
                      fingerprint(st["adam"])==block["parts"]["adam"],"Donor tensors")
                item["inherited_from"]=dict(key=block["key"],file=name(location/"state.pt"),state=block["state"])
            labels[arm]=item
        sources[tag]=labels
        tape=root/"groups.jsonl"
        tracked.update([root/"state.pt",tape,root/"progress.json"])
        raw=tape.read_bytes().splitlines(keepends=True)
        snapshots={}
        for f in root.glob("*/summary.json"):
            b=int(f.parent.name)
            p=f.parent
            tracked.update(p/k for k in ("config.json","summary.json","weights.pt","dev/rides.json","dev/plan.json","dev/result.json"))
            if (p/"dev-native-cpu-replay.json").exists():tracked.add(p/"dev-native-cpu-replay.json")
            cfg=read(p/"config.json")
            s=read(f)
            prefix=b"".join(raw[:s["groups"]])
            check(cfg["initial"]==cfg["config"]["source_weights"]==labels["archive"]["sha"],"Donor hash")
            check(s["config"]==cfg["config"] and cfg["config"]["budget"]==b and digest(p/"weights.pt")==s["weights"] and
                json.loads(raw[s["groups"]-1])["commands"]==s["commands"] and s["updates"]==2*s["groups"],"Historical budget")
            snapshots[b]=dict(config=cfg,weights=s["weights"],dev=s["dev"],groups=s["groups"],updates=s["updates"],
                commands=s["commands"],prefix=sha(prefix),prefix_bytes=len(prefix),protocol="initial" if b in STEPS[tag] else "separate extension",
                state=None)
        check(lineage[tag]["sha256"]==snapshots[65536]["weights"],"Selected weights")
        for b,p in [(max(snapshots),root/"state.pt")]+([(65536,PEAK/"parent-state.pt")] if tag=="R34" else []):
            z=old_state(p)
            s=snapshots[b]
            net=torch.load(root/str(b)/"weights.pt",weights_only=True,map_location="cpu")["state"]
            check(all(torch.equal(t,z["net"][k]) for k,t in net.items()) and all(z[k]==s[k] for k in ("commands","updates","groups"))
                  and z["tape"]==s["prefix_bytes"] and z["schedule"].i==s["groups"] and
                  len(z["adam"]["state"])==10 and all(int(v["step"])==s["updates"] for v in z["adam"]["state"].values()),"State budget")
            s["state"]=dict(file=name(p),sha=digest(p),net=fingerprint(z["net"]),adam=fingerprint(z["adam"]),
                scheduler=fingerprint(normalize(z["schedule"])),rng=fingerprint([z["rng"],z["cpu"],z["cuda"]]))
        experiments[tag]=dict(path=name(root),snapshots=snapshots,planned=STEPS[tag],consumed=65536)
    check(experiments["R34"]["snapshots"][65536]["prefix"]==old_parent["prefix"],"Peak prefix")
    files={}
    for p in sorted(tracked):
        h=digest(p)
        if name(p) in roots:check(h==roots[name(p)]["sha256"],"E107 old source "+name(p))
        if p.is_relative_to(H):
            key=p.relative_to(H).as_posix()
            if key in prev["hashes"]:check(h==prev["hashes"][key],key)
        files[name(p)]=dict(sha256=h,bytes=p.stat().st_size)
    payload=dict(utc=datetime.now(timezone.utc).isoformat(),root=str(D),study="E-0108",files=files,runs=experiments,parents=sources,
        code={k:sha(v) for k,v in blobs.items()},build="elite_initializer.py and pooled_groups.py from E-0107 registered/. Registered night.py = first 129 lines of review-20261212/before/E-0103/night.py plus implementation-family-course-v1/night.py from line 126, SHA-256 checked against registration.",
        limit="Historical checkpoint bindings, not a proof of historical resumes. R28 lacks an identified complete state at 65536. Extra R34 thresholds belong to achieved-continuation.")
    ROOT.mkdir()
    with zipfile.ZipFile(ROOT/"before-online.zip","x",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in sorted(tracked):z.write(f,name(f))
        for k,v in blobs.items():z.writestr(k,v)
        z.writestr("manifest.json",pack(payload))
    with (ROOT/"manifest.json").open("xb") as f:f.write(pack(payload))
    result=verify()
    with (ROOT/"seal.json").open("xb") as f:f.write(pack(result))
    print(result,flush=True)

def verify():
    m=read(ROOT/"manifest.json")
    path=ROOT/"before-online.zip"
    seal=dict(archive=digest(path),manifest=digest(ROOT/"manifest.json"),files=len(m["files"]),code=len(m["code"]),size=path.stat().st_size)
    with zipfile.ZipFile(path) as z:
        check(sha(z.read("manifest.json"))==seal["manifest"] and len(z.namelist())==1+seal["code"]+seal["files"],"Manifest")
        for k,t in m["files"].items():check(sha(z.read(k))==t["sha256"]==digest(D/k),k)
        for k,t in m["code"].items():check(sha(z.read(k))==t,k)
    if (ROOT/"seal.json").exists():check(read(ROOT/"seal.json")==seal,"Changed archive")
    return seal

if __name__=="__main__":
    if sys.argv[1:]==["--verify"]:print(verify())
    else:capture()
