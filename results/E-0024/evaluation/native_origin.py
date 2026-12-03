"""Проверка влияния каталога исходника MSVC на воспроизводимость L."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
def sha(data):
    return hashlib.sha256(data).hexdigest()

def sections(data):
    pe=struct.unpack_from("<I",data,0x3c)[0]
    count=struct.unpack_from("<H",data,pe+6)[0]
    i=pe+24+struct.unpack_from("<H",data,pe+20)[0]
    table={}
    for _ in range(count):
        name=data[i:i+8].rstrip(b"\0").decode()
        size,pos=struct.unpack_from("<II",data,i+16)
        table[name]=sha(data[pos:pos+size])
        i+=40
    return table

if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="blind-l24-build-") as tmp:
        env=dict(os.environ,TEMP=tmp,TMP=tmp,BUILD_TMP=tmp)
        build=(ROOT/"build.cmd").read_text()
        # Run from the canonical source directory. Write every compiler output in the private directory.
        build=build.replace('pushd "%~dp0"','pushd "%L24_SOURCE%"').replace('/OUT:corridors.dll','/OUT:"%BUILD_TMP%\\corridors.dll"')
        env["L24_SOURCE"]=str(ROOT)
        cmd=Path(tmp)/"verify.cmd"
        cmd.write_text(build,encoding="ascii")
        proc=subprocess.run(["cmd.exe","/d","/c","verify.cmd"],cwd=tmp,env=env,capture_output=True)
        assert not proc.returncode,proc.stdout+proc.stderr
        published=(ROOT/"corridors.dll").read_bytes()
        new=(Path(tmp)/"corridors.dll").read_bytes()
        report=dict(published=sha(published),rebuilt=sha(new),published_sections=sections(published),rebuilt_sections=sections(new))
        print(json.dumps(report,indent=2))
        (ROOT/"evaluation/native-origin.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")

