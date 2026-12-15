"""Проверка воспроизводимой сборки двух чистых геометрических DLL в отдельном временном каталоге."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

RESULTS=Path(__file__).resolve().parents[2]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(branch,name,extra=()):
    inputs=[f"{branch}/build.cmd",f"{branch}/{name}.cpp",*extra]
    with tempfile.TemporaryDirectory(prefix="blind-native-") as directory:
        root=Path(directory)
        for rel in inputs:
            path=root/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(RESULTS/rel,path)
        env=dict(os.environ,TEMP=str(root),TMP=str(root))
        work=root/branch
        process=subprocess.run(["cmd.exe","/d","/c","build.cmd"],cwd=work,env=env,capture_output=True)
        generated=work/(name+".dll")
        h=digest(generated) if generated.is_file() else None
        published=digest(RESULTS/branch/(name+".dll"))
        result={"files":{rel:digest(RESULTS/rel) for rel in inputs},"published":published,"rebuilt":h,
                "match":h==published,"returncode":process.returncode,
                "compiler_output":(process.stdout+process.stderr).decode("oem",errors="replace")}
        print(name,process.returncode,h,published)
        return result

if __name__=="__main__":
    for branch,name,out,extra in [("E-0021/frontier","frontier","E-0021/evaluation/F04",["E-0020/spatial/spatial.cpp"]),
                                   ("E-0024","corridors","E-0024/evaluation",[])]:
        path=RESULTS/out
        path.mkdir(exist_ok=True)
        (path/"native-build.json").write_text(json.dumps(verify(branch,name,extra),indent=2)+"\n",encoding="utf-8")

