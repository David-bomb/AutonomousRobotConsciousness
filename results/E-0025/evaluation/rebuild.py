"""Пересборка нативных файлов M/Q в отдельный каталог без запуска эпизодов."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
import sys

results=Path(__file__).resolve().parents[2]
arm=sys.argv[1] if len(sys.argv)>1 else "E-0025"
name={"E-0025":"lattice","E-0027":"rooms","E-0033":"cert"}[arm]
ROOT=results/arm
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

with tempfile.TemporaryDirectory(prefix="verify-m25-") as directory:
    tmp=Path(directory)
    source=ROOT/"build.cmd"
    command=source.read_text().replace('pushd "%~dp0"','pushd "%M25_SOURCE%"')
    command=command.replace('/OUT:'+name+'.dll','/OUT:"%M25_BUILD%\\'+name+'.dll"')
    (tmp/"verify.cmd").write_text(command,encoding="ascii")
    env=dict(os.environ,TEMP=directory,TMP=directory,M25_SOURCE=str(ROOT),M25_BUILD=directory)
    result=subprocess.run(["cmd.exe","/d","/c","verify.cmd"],cwd=tmp,env=env,capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    report=dict(build=sha(source),source=sha(ROOT/(name+".cpp")),published=sha(ROOT/(name+".dll")),rebuilt=sha(tmp/(name+".dll")))
    if arm in {"E-0027","E-0033"}:
        report["included_worlds_cpp"]=sha(results/"E-0020/posterior/worlds.cpp")
    report["match"]=report["published"]==report["rebuilt"]
    print(report)
    (ROOT/"evaluation/native-build.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")

