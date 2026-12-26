from safe109 import *
from functools import lru_cache
SEAL=K/"seal.json"

@lru_cache(maxsize=1)
def mount():
    return read(filesame(MOUNT/"manifest.json",read(SEAL)["manifest"]))
def verify():
    raw=(MOUNT/"manifest.json").read_bytes()
    m=json.loads(raw)
    p=MOUNT/"before.zip"
    with zipfile.ZipFile(p) as z:
        check(z.read("manifest.json")==raw and len(z.namelist())==1+len(m["files"])+len(m["code"]),"Manifest")
        for k,r in m["files"].items():check(sha(z.read(k))==r["sha"]==digest(D/k),k)
        for k,v in m["code"].items():check(sha(z.read("registered/"+k))==v,k)
    seal=dict(archive=digest(p),manifest=sha(raw),bytes=p.stat().st_size,files=len(m["files"]),code=len(m["code"]),
        verifier=digest(Path(__file__)),original_repack_identical=pack(m)==raw,
        note="Original manifest bytes equal inside and outside ZIP. JSON decoding converts integer threshold keys to strings, changing sorted serialization.")
    bind(SEAL,seal)
    print(seal,flush=True)
def source(k):
    m=mount()
    if k in m["code"]:
        with zipfile.ZipFile(MOUNT/"before.zip") as f:raw=f.read("registered/"+k)
        check(sha(raw)==m["code"][k],k)
        return raw.decode("utf8")
    return filesame(F/k,m["files"][name(F/k)]["sha"]).read_text("utf-8-sig")
if __name__=="__main__":verify()
