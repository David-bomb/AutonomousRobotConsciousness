"""Preserve all wave-three comparison trajectories and a portable copy of recent experiment code."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import shutil
import subprocess
from prepare_wave3 import HERE, ROOT, DIP, digest
from stage_wave4 import install


def archive():
    decision=json.loads((HERE/"wave3-decision.json").read_bytes())
    versions=[("path-pilot",13),("path-head",13),("fork-risk",1),("rescue",3)]
    target=HERE/"wave3-selection.zip"
    names=[]
    for v,i in versions:
        for split in decision["splits"]:
            rows=list((HERE/"survey/action-search"/v/split).glob(f"*.{i}.json"))
            assert len(rows)==100
            names.extend(rows)
    if target.exists():
        with ZipFile(target) as z:
            assert set(z.namelist())=={p.relative_to(HERE).as_posix() for p in names}
            for p in names:assert z.read(p.relative_to(HERE).as_posix())==p.read_bytes()
    else:
        with ZipFile(target.with_suffix(".tmp"),"x",compression=ZIP_DEFLATED,compresslevel=7) as z:
            for p in sorted(names):z.write(p,p.relative_to(HERE))
        target.with_suffix(".tmp").replace(target)
    return target


def main():
    assert subprocess.check_output(["git","-C",str(ROOT),"branch","--show-current"],text=True).strip()=="RL-2steps"
    z=archive()
    files=[z,HERE/"archive_comparisons.py",HERE/"progress.md",HERE/"data-and-selection.md"]
    survey=HERE/"survey"
    for name in ["search.py","goal_data.cpp","build_goal.cmd","goal_data.dll","fit_goal.py","goal_model.py",
                 "goal.pt","goal-fit.json","goal-samples.json","exit_route.py","identity_data.cpp","identity_data.dll",
                 "build_identity.cmd","identity_model.py","fit_identity.py","identity.pt","identity-fit.json",
                 "identity-samples.json","identity_policy.py","origin_posterior.cpp","origin_posterior.dll",
                 "build_origin.cmd","origin_routes.py","observer_teacher.py","observe-student.json","observe-student.pt",
                 "lookback_train.py","composed.py","risk_teacher.cpp","risk_teacher.dll","build_risk.cmd",
                 "fit_risk.py","risk_model.py","fork-risk.pt","rescue_train.py","rescue_model.py","rescue.json","rescue.pt",
                 "vector_rl.py","vector_policy.py","vector_stage.cpp","vector_stage.dll","build_vector.cmd","vector-audit.json",
                 "episode-actor2.pt","fit_options.py","option_gate.py","option_training.py"]:
        p=survey/name
        if not p.is_file():raise FileNotFoundError(p)
        files.append(p)
    for p in files:
        install(p,DIP/p.relative_to(HERE),digest(p))
    print(len(files),"files including",len(zip_names(z)),"trajectories")


def zip_names(path):
    with ZipFile(path) as z:return z.namelist()


if __name__=="__main__":
    main()
