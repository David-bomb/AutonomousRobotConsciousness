"""Collect training arrays and their physical routes with per-shard verification."""
import gzip
import json
import zipfile
from banks import HERE,put,sha


def main():
    fitting=json.loads((HERE/"training-manifest.json").read_bytes())["shards"]
    calibrating=json.loads((HERE/"calibration-report.json").read_bytes())["shards"]
    bundle=HERE/"training-states.zip"
    files={}
    for root,parts in (("samples",fitting),("calibration",calibrating)):
        for item in parts:
            f=HERE/root/item["file"];assert sha(f)==item["sha256"]
            files[f.relative_to(HERE).as_posix()]=item["sha256"]
            receipt=f.with_suffix(".json")
            files[receipt.relative_to(HERE).as_posix()]=sha(receipt)
    if not bundle.exists():
        with zipfile.ZipFile(bundle.with_suffix(".tmp"),"w") as z:
            for key in sorted(files):
                info=zipfile.ZipInfo(key,(2026,1,1,0,0,0))
                if key.endswith(".json"):info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,(HERE/key).read_bytes())
        bundle.with_suffix(".tmp").rename(bundle)
    with zipfile.ZipFile(bundle) as z:
        from hashlib import sha256
        assert set(files)==set(z.namelist())
        assert all(sha256(z.read(k)).hexdigest()==v for k,v in files.items())
    logs=[]
    for item in calibrating:
        path=(HERE/"calibration"/item["file"]).with_suffix(".json")
        logs.extend(json.loads(path.read_bytes())["routes"])
    archive=HERE/"calibration-routes.json.gz"
    if not archive.exists():
        with archive.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as g:
            g.write(json.dumps(logs,separators=(",",":")).encode())
    put(HERE/"training-archive.json",dict(file=bundle.name,sha256=sha(bundle),bytes=bundle.stat().st_size,
        arrays=len(fitting),calibration_arrays=len(calibrating),calibration_routes=len(logs),
        calibration_routes_sha256=sha(archive),early_routes_sha256=sha(HERE/"training-routes.json.gz")))


def unpack():
    from pathlib import PurePosixPath
    archive=HERE/"training-states.zip"
    assert sha(archive)==json.loads((HERE/"training-archive.json").read_bytes())["sha256"]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            p=PurePosixPath(name)
            assert len(p.parts)==2 and p.parts[0] in ("samples","calibration") and p.suffix in (".json",".npz")
            target=HERE/p.parts[0]/p.name;target.parent.mkdir(exist_ok=True);data=z.read(name)
            if target.exists():assert target.read_bytes()==data
            else:target.write_bytes(data)


if __name__=="__main__":
    import sys
    unpack() if "unpack" in sys.argv else main()
