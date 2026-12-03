"""Store refitted models relative to the verified, unchanged files in the Diplom checkout."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def relative(path,root):
    return path.resolve().relative_to(root.resolve()).as_posix()


def create(archive, repository, specs):
    models={}
    objects={}
    for wave,filename in specs:
        spec_path=Path(filename).resolve()
        root=spec_path.parents[3]
        seal=json.loads(spec_path.read_bytes())
        files={relative(spec_path,root):digest(spec_path)}
        for name,expected in seal["files"].items():
            src=(spec_path.parent/name).resolve()
            if digest(src)!=expected:raise ValueError(f"Seal does not match {src}")
            files[relative(src,root)]=expected
        for name,normalized_hash in seal.get("extra_train",{}).items():
            src=(spec_path.parent/name).resolve()
            if sha256(src.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=normalized_hash:
                raise ValueError(f"Training bank differs from seal: {src}")
            files[relative(src,root)]=digest(src)
        for name,h in files.items():
            old=repository/name
            if not old.is_file() or digest(old)!=h:
                objects[h]=root/name
        models[wave]=dict(seal=relative(spec_path,root),sha256=digest(spec_path),files=files)
    with ZipFile(archive,"x",compression=ZIP_DEFLATED) as out:
        out.writestr("models.json",json.dumps(models,indent=2,ensure_ascii=False))
        for h,path in sorted(objects.items()):
            out.write(path,"objects/"+h)


def materialize(archive, repository, wave, destination=None):
    if destination is not None and destination.exists():
        raise FileExistsError(f"Use an unused directory: {destination}")
    with ZipFile(archive) as src:
        model=json.loads(src.read("models.json"))[wave]
        for name,expected in model["files"].items():
            ref=repository/name
            relative(ref,repository)
            blob="objects/"+expected
            if blob in src.namelist():
                stream=src.open(blob)
            else:
                stream=ref.open("rb")
            target=destination/name if destination is not None else None
            with stream:
                if target is None:
                    actual=file_digest(stream,"sha256").hexdigest()
                else:
                    relative(target,destination)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open("xb") as out:shutil.copyfileobj(stream,out)
                    actual=digest(target)
            if actual!=expected:raise ValueError(f"{name}: expected {expected}, found {actual}")
    print(wave,len(model["files"]),"verified; seal",model["seal"],model["sha256"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--diplom",required=True,type=Path)
    actions=cli.add_subparsers(dest="action",required=True)
    pack=actions.add_parser("create")
    pack.add_argument("--model",action="append",required=True,nargs=2,metavar=("WAVE","SEAL"))
    for method in ("check","restore"):
        op=actions.add_parser(method);op.add_argument("wave")
        if method=="restore":op.add_argument("directory",type=Path)
    args=cli.parse_args()
    if args.action=="create":create(args.archive,args.diplom,args.model)
    else:materialize(args.archive,args.diplom,args.wave,getattr(args,"directory",None))
