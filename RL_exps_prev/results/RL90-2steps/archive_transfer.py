"""Compare accepted worker releases byte-for-byte, then archive those exact files in Diplom."""
import subprocess
from prepare_wave3 import HERE, DIP, ROOT, digest
from stage_wave4 import install


def main():
    git=["git","-C",str(ROOT)]
    assert subprocess.check_output(git+["branch","--show-current"],text=True).strip()=="RL-2steps"
    paths=[]
    def mirror(src,target):
        install(src,target,digest(src))
        paths.append(target)
    for family,count in (("first-choice",24),("single-service",133),("topology",107)):
        lab=HERE.parent/"diplom-rl90-transfer"/family
        folder=DIP/"transfer"/family
        members=sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        assert len(members)==count,(family,len(members))
        for path in members:
            relative=path.relative_to(folder)
            assert path.suffix in (".json",".jsonl",".py",".md",".pt",".zip",".dll",".cmd",".inc",".cpp",".bin",".npz")
            candidates=[lab/relative,lab/"release"/relative]
            assert any(p.is_file() and digest(p)==digest(path) for p in candidates),path
            paths.append(path)
    for name in (".gitattributes","archive_transfer.py","make_replay_folder.py","check_entry.py"):
        mirror(HERE/name,DIP/name)
    for study in ("margins","origin"):
        lab=HERE.parent/f"diplom-rl90-{study}"
        for name in ("brief.json","README.md"):
            if (lab/name).is_file():mirror(lab/name,DIP/study/name)
    selected=sorted({p.relative_to(ROOT).as_posix() for p in paths})
    listing=HERE/"work"/"accepted-transfer-paths.txt"
    listing.write_bytes(("\n".join(selected)+"\n").encode())
    subprocess.run(git+["add","--force","--pathspec-from-file="+str(listing)],check=True)
    status=subprocess.run(git+["diff","--cached","--quiet","--",*selected])
    if status.returncode==1:
        subprocess.run(git+["commit","--only","-m","Preserve three accepted physical transfer experiments and complete training sources",
                            "--pathspec-from-file="+str(listing)],check=True)
    elif status.returncode:raise RuntimeError(status.returncode)
    print(f"Verified {len(selected)} release files",flush=True)


if __name__=="__main__":main()
