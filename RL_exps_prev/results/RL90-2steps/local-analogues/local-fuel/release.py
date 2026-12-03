from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from importlib.metadata import version
import io,itertools,json,os,platform,shutil,sys,tempfile
from common import HERE,SOURCE,RUN,SEEDS,read,write,sha
FILES="""common.py analogs.py analogues.cpp analogues.dll build.cmd controller.py banks.py observe.py measure.py metrics_io.py
freeze.py check_retrieval.py explain.py ledger.py physical.py verify_physical.py common_choices.py rebuild.py report.py release.py publish.ps1 submission.py
plan.md registration.json training.json banks.json excluded.txt pilot-build.json index-build.json core-freeze.json selection.json choice.json
validation.json retrieval-checks.json local-explanations.json common-directions.json paired-finishes.json common-finishes.json physical-audit.json""".split()
def archive(path,members):
    with ZipFile(path,"w") as z:
        for name,f in sorted(members.items()):
            data=f.read_bytes() if isinstance(f,Path) else f
            info=ZipInfo(name,(1980,1,1,0,0,0));z.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=6)
    with ZipFile(path) as z:assert z.testzip() is None
def main():
    from report import render
    from rebuild import rebuild
    from freeze import main as check
    check();dest=HERE/"release";dest.mkdir(exist_ok=True)
    allfiles=FILES+[s+".jsonl" for s in SEEDS]+[s+"-"+stem+".json" for s in list(SEEDS)[3:] for stem in ("prefix","inference")]
    for name in allfiles:shutil.copy2(HERE/name,dest/name)
    raw={p.relative_to(HERE).as_posix():p for pat in ("prefixes-*","predictions-*","paired-trips","paired-supplement")
         for folder in HERE.glob(pat) for p in folder.glob("*.json")}
    assert len([k for k in raw if k.startswith("prefixes-")])==600 and len([k for k in raw if k.startswith("predictions-")])==600
    assert len([k for k in raw if k.startswith("paired-trips/")])==24
    archive(dest/"raw.zip",raw);buf=io.BytesIO()
    with SOURCE.open(encoding="utf8") as source:
        for rawrow in itertools.islice(source,6000,10000):
            r=json.loads(rawrow);buf.write((json.dumps({k:r[k] for k in ("geometry","name","grid")},separators=(",",":"))+"\n").encode())
    archive(dest/"inputs.zip",{"training-grids.jsonl":buf.getvalue()})
    # The same index is built bit-for-bit from these archived grids, then discarded. Keep one file per destination.
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        p=Path(temp)/"reconstructed.bin";rebuild(dest,p);assert sha(p)==sha(HERE/"index.bin")
    if not (dest/"index.bin").exists():shutil.copyfile(HERE/"index.bin",dest/"index.bin")
    assert sha(dest/"index.bin")==read(HERE/"index-build.json")["sha"]
    (dest/"README.md").write_text(render(),encoding="utf8")
    write(dest/"environment.json",dict(python=sys.version,os=platform.platform(),numpy=version("numpy"),torch=version("torch"),
          w9_seal=sha(RUN/"wave9/seal.json"),upstream_runtime=str(RUN/"survey"),verified_parent_files=read(HERE/"core-freeze.json")["parents"]))
    listed={p.name:p for p in dest.iterdir() if p.is_file() and p.name not in ("index.bin","manifest.json","complete.zip")}
    write(dest/"manifest.json",dict(files={k:sha(p) for k,p in sorted(listed.items())},raw_entries=len(raw),
          deployed_index=dict(filename="index.bin",sha=sha(dest/"index.bin"),size=(dest/"index.bin").stat().st_size,
                              reproduce="Use rebuild.py with inputs.zip and training.json",in_complete_zip=False)))
    archive(dest/"complete.zip",{**listed,"manifest.json":dest/"manifest.json"})
    print("release files",len(listed)+3,"full",sha(dest/"complete.zip"),flush=True)
if __name__=="__main__":main()
