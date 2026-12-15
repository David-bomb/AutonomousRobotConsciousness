from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import platform,shutil,sys
from importlib.metadata import version
from common import HERE,DIP,RUN,read,write,sha
FILES="""common.py model.py branches.py fit.py autonomous.py banks.py pre_freeze.py ledger.py check_routes.py duration_table.py analyze.py
verify_model.py verify_behavior.py report.py release.py unpack.py submission.py publish.ps1
plan.md registration.json banks.json excluded.txt pre-physical.json diagnostic-lock.json training-rows.json
train-duration.json internal-duration.json train-physics.json internal-physics.json mechanism.json""".split()
def archive(path,members):
    with ZipFile(path,"w") as z:
        for name,p in sorted(members.items()):
            info=ZipInfo(name,(1980,1,1,0,0,0));z.writestr(info,p.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
    with ZipFile(path) as z:assert z.testzip() is None
    with ZipFile(path) as z:assert len(set(z.namelist()))==len(z.infolist())
def main():
    from pre_freeze import main as check
    from report import render
    check();dest=HERE/"release";dest.mkdir(exist_ok=True)
    raw={};files=FILES+["bank-"+str(i)+".jsonl" for i in range(101,118)]
    scripts=read(HERE/"pre-physical.json");parents={Path(k).as_posix():DIP/k for k in scripts["parents"]}
    for i in range(104,118):
        for kind in ("options","behavior"):
            d=HERE/f"{kind}-{i}";assert len(list(d.glob("*.json")))==100
            raw.update({p.relative_to(HERE).as_posix():p for p in d.glob("*.json")});files.append(f"{kind}-{i}.json")
    trained=read(HERE/"diagnostic-lock.json")["eligible"];stages=[]
    if trained:
        files.extend(["heads.json","choice.json","internal.json","model-audit.json"])
        stages=[103,114,115,116,117]+([101,102] if read(HERE/"internal.json")["qualified"] else [])
        for i in stages:
            for prefix in ("api","autonomous"):
                d=HERE/f"{prefix}-{i}";assert len(list(d.glob("*.json")))==100,d
                raw.update({p.relative_to(HERE).as_posix():p for p in d.glob("*.json")});files.append(f"{prefix}-{i}.json")
    for f in files:shutil.copy2(HERE/f,dest/f)
    archive(dest/"raw.zip",raw)
    for k,h in scripts["parents"].items():assert sha(DIP/k)==h
    runtime={}
    for key,expected in read(RUN/"wave9/seal.json")["files"].items():
        p=(RUN/"wave9"/key).resolve();assert sha(p)==expected
        path=p.relative_to(DIP).as_posix()
        if p.name=="paths.bin":runtime[path]=expected
        else:parents[path]=p
    # Additional publicly deployed components used by the grammar on true snapshots.
    for folder,names in {"survey":"global_atlas.py composed.py opening_model.py policy.py survey.dll","geodesics/geodesic-fuel":"common.py"}.items():
        for n in names.split():
            p=RUN/folder/n
            if p.exists():parents[p.relative_to(DIP).as_posix()]=p
    archive(dest/"components.zip",parents)
    write(dest/"components.json",dict(files={k:sha(p) for k,p in sorted(parents.items())},common_table=runtime))
    write(dest/"environment.json",dict(python=sys.version,platform=platform.platform(),numpy=version("numpy"),torch=version("torch"),
            health_period=2,training_entries=list(range(104,114)),held_entries=list(range(114,118)),autonomous=stages))
    (dest/"README.md").write_text(render(),encoding="utf8")
    listed={p.name:p for p in dest.iterdir() if p.is_file() and p.name not in ("complete.zip","manifest.json")}
    write(dest/"manifest.json",dict(files={k:sha(p) for k,p in sorted(listed.items())},raw_entries=len(raw),training_gate=trained,autonomous=stages,
        intended_runtime="Canonical Diplom project, frozen W9 and publicly supplied walk_grammar",common_table=runtime))
    archive(dest/"complete.zip",{**listed,"manifest.json":dest/"manifest.json"})
    print("release",len(listed)+2,sha(dest/"complete.zip"),flush=True)
if __name__=="__main__":main()
