"""Archive the raw matched failure/finish data and CPU-checkable native training sources."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import subprocess
from prepare_wave3 import HERE,ROOT,DIP,digest
from stage_wave4 import install


def main():
    assert subprocess.check_output(["git","-C",str(ROOT),"branch","--show-current"],text=True).strip()=="RL-2steps"
    survey=HERE/"survey"
    sample=survey/"branch-returns"
    assert len(list(sample.glob("sample-*.npz")))==180 and json.loads((sample/"summary.json").read_bytes())["actual_branches"]==45621
    ranges=[sample,survey/"lookback-data/11200-400",survey/"teaching-data/11000-120"]
    files=sorted(p for d in ranges for p in d.iterdir() if p.suffix in (".npz",".json"))
    output=HERE/"terminal-training-2.zip"
    if not output.exists():
        with ZipFile(output.with_suffix(".partial"),"x",compression=ZIP_DEFLATED,compresslevel=4) as z:
            for p in files:z.write(p,p.relative_to(HERE))
        output.with_suffix(".partial").replace(output)
    with ZipFile(output) as z:
        assert len(z.namelist())==len(files)
        assert all(z.read(p.relative_to(HERE).as_posix())==p.read_bytes() for p in files)
    files=[output,HERE/"archive_terminal.py",HERE/"progress.md",HERE/"data-and-selection.md",HERE/".gitattributes"]
    for name in ["vector_branches.cpp","vector_branches.dll","vector_check.cpp","vector_check.dll","vector_rl.py","vector_stage.cpp",
                 "vector_stage.dll","vector-fit.json","vector-audit.json","build_vector_check.cmd","build_vector.cmd","build_branches.cmd",
                 "vector_policy.py","vector-actor.pt","branch_returns.py","branch-actor.pt","branch-actor.json",
                 "check_branches.py","branches-audit.json","lookback_train.py","lookback.pt","lookback.json","clone_wave4.py","search.py"]:
        files.append(survey/name)
    for p in files:install(p,DIP/p.relative_to(HERE),digest(p))
    print(output.name,digest(output),output.stat().st_size,len(files))


if __name__=="__main__":main()
