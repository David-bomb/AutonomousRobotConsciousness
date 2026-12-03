"""Publish byte-verified research packages to the dedicated project branch."""
import argparse
import subprocess
from prepare_wave3 import HERE,DIP,ROOT,digest
from stage_wave4 import install


def main(study,families):
    git=["git","-C",str(ROOT)]
    assert subprocess.check_output(git+["branch","--show-current"],text=True).strip()=="RL-2steps"
    project=HERE.parent/("diplom-rl90-"+study)
    paths=[]
    for family in families:
        local=project/family
        remote=DIP/study/family
        assert remote.is_dir() and local.is_dir()
        members=sorted(p for p in remote.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        assert members
        for p in members:
            rel=p.relative_to(remote)
            src=next((a/rel for a in (local,local/"release") if (a/rel).is_file() and digest(a/rel)==digest(p)),None)
            if src is None:raise ValueError(f"Unmatched project file {p}")
            paths.append(p)
    for src,dest in ((HERE/".gitattributes",DIP/".gitattributes"),(HERE/"archive_workers.py",DIP/"archive_workers.py"),
                     (project/"brief.json",DIP/study/"brief.json"),(project/"README.md",DIP/study/"README.md")):
        if src.exists():
            install(src,dest,digest(src))
            paths.append(dest)
    selected=sorted({x.relative_to(ROOT).as_posix() for x in paths})
    ref=HERE/"work"/("accepted-"+study+"-paths.txt")
    ref.write_bytes(("\n".join(selected)+"\n").encode())
    subprocess.run(git+["add","--force","--pathspec-from-file="+str(ref)],check=True)
    staged=set(subprocess.check_output(git+["diff","--cached","--name-only","-z"]).decode("utf8").split("\0"))
    if staged.intersection(selected):
        subprocess.run(git+["commit","--only","-m","Preserve verified "+study+" experiments and physical evidence",
                        "--pathspec-from-file="+str(ref)],check=True)
    print(len(selected),"verified project files",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("study",choices=["margins","origin","witness","late","resource","contact","directions","geodesics",
                                        "messages","service-sequence","time-reserve","inpainting","curriculum","entry-review","belief-rollout","policy-history","capacity-filter","reverse-gauge","local-analogues","history-future","service-options","raw-replication","episode-search","mandatory-descent","witness-exit","slope-composition","relabel-descent","witness-pairs"])
    parser.add_argument("families",nargs="+",choices=["arrival-margin","contingent-probe","inverse-history",
                        "arrival-arbitration","specific-stations","exact-pair","terminal-options","budget-returns","contact-values","family-fuel","family-mandatory-test","geodesic-fuel",
                        "gauge-message","second-contact","delay-values","conditioned-layouts","hard-terminal","abi","closed-loop-worlds","replay-origins","paired-history","reverse-choice","local-fuel","joint-w9","duration","raw-h24","paired-parameters","critical-fuel","last-frontier","priority-policy","conditional-layouts","pair-frontiers"])
    a=parser.parse_args()
    main(a.study,a.families)
