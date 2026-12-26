from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED
import hashlib,platform,shutil,sys
from common import HERE,DIP,RUN,read,write,sha

def archive(path,members):
    with ZipFile(path,"w") as z:
        for name,p in sorted(members.items()):
            info=ZipInfo(name,(1980,1,1,0,0,0))
            z.writestr(info,p.read_bytes(),compress_type=ZIP_STORED if p.suffix in {".zip",".npz"} else ZIP_DEFLATED,compresslevel=6)
    with ZipFile(path) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.infolist())

def main():
    import freeze,report
    freeze.main()
    dst=HERE/"release";dst.mkdir(exist_ok=True)
    def paths(names):return {k:HERE/k for k in names}
    docs=paths("plan.md registration.json freeze.json geometry.txt excluded.txt banks.json preliminary.json uncalibrated.json heads.json calibration.json terminal-fit.json model-audit.json action-analysis.json evaluation.json".split())
    docs.update({p.name:p for p in HERE.glob("*.py")});docs.update(paths(["publish.ps1","audit_pipeline.ps1","cross-check.json"]))
    for i in (101,102,103,*range(201,241)):docs.update(paths([f"bank-{i}.jsonl"]))
    if (HERE/"choice.json").is_file():docs.update(paths(["choice.json"]))
    stages=[i for i in (103,101,102) if (HERE/f"trips-{i}.json").is_file()]
    groups={i:["samples","data-audit"] for i in range(201,233)}
    groups.update({i:["returns"] for i in range(233,241)});groups.update({i:["trips","api"] for i in stages})
    raw={};arrays={}
    for i,kinds in groups.items():
        for kind in kinds:
            key=f"{kind}-{i}";files=list((HERE/key).glob("*.json"));assert len(files)==100,key
            raw.update({p.relative_to(HERE).as_posix():p for p in files});docs.update(paths([key+".json"]))
        if 201<=i<=232:
            key=f"features-{i}";docs.update(paths([key+".json"]));arrays.update(paths([key+".npz"]))
            assert sha(HERE/(key+".npz"))==read(HERE/(key+".json"))["sha"]
        if 233<=i<=240:docs.update(paths([f"terminal-audit-{i}.json"]))
    seal=read(HERE/"freeze.json")
    parents={k:DIP/k for k in seal["parents"]};big={}
    for k,h in seal["parents"].items():assert sha(parents[k])==h
    for k,h in read(RUN/"wave9/seal.json")["files"].items():
        p=(RUN/"wave9"/k).resolve();assert sha(p)==h;parents[p.relative_to(DIP).as_posix()]=p
    for folder,names in {"survey":"global_atlas.py composed.py opening_model.py policy.py survey.dll growth_sampler.dll fuel_gate.py fuel_repair_bridge.py fuel-walk-rank.npz","geodesics/geodesic-fuel":"common.py"}.items():
        for k in names.split():
            p=RUN/folder/k
            if p.is_file():parents[p.relative_to(DIP).as_posix()]=p
    for mod in list(sys.modules.values()):
        filename=getattr(mod,"__file__",None)
        if filename:
            p=Path(filename).resolve()
            if p.is_relative_to(DIP) and p.suffix==".py" and not p.is_relative_to(DIP/"venv"):
                parents[p.relative_to(DIP).as_posix()]=p
    for k,p in list(parents.items()):
        if p.name=="paths.bin":big[k]=sha(p);del parents[k]
    for k,p in docs.items():shutil.copy2(p,dst/k)
    archive(dst/"raw.zip",raw);archive(dst/"features.zip",arrays);archive(dst/"components.zip",parents)
    write(dst/"components.json",dict(files={k:sha(p) for k,p in sorted(parents.items())},external_table=big))
    write(dst/"environment.json",dict(python=sys.version,platform=platform.platform(),numpy=version("numpy"),torch=version("torch"),health_period=2,stages=stages))
    (dst/"README.md").write_text(report.render(),encoding="utf8")
    listed={p.name:p for p in dst.iterdir() if p.is_file() and p.name not in ("complete.zip","manifest.json")}
    write(dst/"manifest.json",dict(files={k:sha(p) for k,p in sorted(listed.items())},raw_entries=len(raw),arrays=len(arrays),cold=stages,external_table=big))
    archive(dst/"complete.zip",{**listed,"manifest.json":dst/"manifest.json"})
    print("complete",len(listed)+2,sha(dst/"complete.zip"),flush=True)
if __name__=="__main__":main()
