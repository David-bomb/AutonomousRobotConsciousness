"""Preserve a checked control, its exact loader dependencies and the two reports in the Diplom branch."""
import argparse
import json
import subprocess

from prepare_wave3 import DIP, HERE, ROOT, digest
from stage_wave4 import install


def main(wave):
    git=["git","-C",str(ROOT)]
    assert subprocess.check_output(git+["branch","--show-current"],text=True).strip()=="RL-2steps"
    target=DIP/f"wave{wave}-control"
    evidence=HERE/f"wave{wave}-control"/"independent-replay.json"
    receipt=json.loads(evidence.read_bytes())
    assert receipt["summary"]==digest(target/"summary.json")
    assert receipt["episodes"]==digest(target/"episodes.json") and receipt["dev_exact_actions"]==100
    destseal=DIP/f"wave{wave}"/"seal.json"
    assert receipt["seal"]==digest(destseal)
    paths=[destseal]
    def copy_artifact(src,dest):
        install(src,dest,digest(src))
        paths.append(dest)
    copy_artifact(evidence,target/evidence.name)
    dev=HERE/f"wave{wave}"/"development-actions.jsonl"
    if dev.exists():
        copy_artifact(dev,destseal.parent/dev.name)
    for name in (".gitattributes","audit_control.py","archive_control.py","make_replay_folder.py","progress.md","early-experiments.md"):
        copy_artifact(HERE/name,DIP/name)
    manifest=json.loads(destseal.read_bytes())
    for name,expected in manifest["files"].items():
        src=(destseal.parent/name).resolve()
        assert src.is_relative_to(ROOT) and digest(src)==expected
        # The large raw, ignored wave1 path dictionary is already archived as an xz.
        if src.is_relative_to(DIP) and "paths.bin"!=src.name:
            paths.append(src)
    for name,expected in manifest["extra_train"].items():
        src=(destseal.parent/name).resolve()
        if src.parent in (destseal.parent,DIP/f"transfer-banks-{wave}"):
            assert digest(src)==expected
            paths.append(src)
    paths.extend([target/k for k in ("summary.json","conditions.json","episodes.json")])
    for split in ("dev","I","II","III"):
        files=sorted((target/split).glob("*.jsonl.gz"))
        assert len(files)==100
        paths.extend(files)
    sources=sorted({p.relative_to(ROOT).as_posix() for p in paths})
    # Use one scoped commit to avoid including any unrelated staging area changes.
    listing=HERE/f"wave{wave}-control"/"git-paths.txt"
    listing.write_bytes(("\n".join(sources)+"\n").encode())
    # git add receives just the new report, traces and already registered dependencies.
    subprocess.run(git+["add","--force","--pathspec-from-file="+str(listing)],check=True)
    subprocess.run(git+["commit","--only","-m",f"Preserve wave {wave} frozen control and independent action replay",
                        "--pathspec-from-file="+str(listing)],check=True)
    for name,expected in json.loads(destseal.read_bytes())["files"].items():
        src=(destseal.parent/name).resolve()
        if src.is_relative_to(DIP) and src.name!="paths.bin" and ("transfer" in src.parts or src.parent==destseal.parent):
            blob=subprocess.check_output(git+["show","HEAD:"+src.relative_to(ROOT).as_posix()])
            # Text Git blobs can use LF for CRLF worktree files. New frozen files are stored verbatim.
            from hashlib import sha256
            assert sha256(blob).hexdigest()==expected,(src,expected)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wave",type=int)
    main(p.parse_args().wave)
