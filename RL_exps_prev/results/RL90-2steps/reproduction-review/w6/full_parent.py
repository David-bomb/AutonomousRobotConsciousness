"""Stage the refitted W6 on top of an independently sealed, refitted W4."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from refit import DIP, OUT, RL, STUDY, read, save, digest
sys.path.insert(0,str(OUT.parent))
from frozen_validation import stage_inputs, run

WORK=OUT/"full"
RUNTIME=WORK/"runtime"
TARGET=RUNTIME/"results/RL90-2steps"


def replacements(parent):
    old_parent=RL/"wave4/seal.json"
    spec=read(parent)
    versions={}
    for name,h in spec["files"].items():
        path=(parent.parent/name).resolve()
        if digest(path)!=h:raise ValueError(f"Unverified parent dependency: {name}")
        rel=(old_parent.parent/name).resolve().relative_to(DIP).as_posix()
        versions[rel]=path
    versions[old_parent.relative_to(DIP).as_posix()]=parent
    versions["results/RL90-2steps/survey/opening.pt"]=OUT/"trained/opening.pt"
    versions["results/RL90-2steps/survey/path-pilot.pt"]=OUT.parent/"path-heads/path-pilot.pt"
    own=read(RL/"wave6/seal.json")["files"]
    actual={(RL/"wave6"/n).resolve().relative_to(DIP).as_posix() for n in own}
    return {name:path for name,path in versions.items() if name in actual}


def selection_inputs(parent):
    files=replacements(parent)
    stage_inputs("wave6",WORK,files)
    # Dependencies unique to the three old search opponents, the shared physical scorer,
    # and the registered search code. They are frozen inputs outside the five refits.
    extras=set(read(OUT/"selection-runtime-inputs.json"))
    extras.update(read(STUDY/"wave6-candidates.json")["files"])
    extras.update(("wave6-plan.json","fresh-development.json"))
    for name in sorted(extras):
        if digest(RL/name)!=digest(STUDY/name):raise ValueError(f"Lab and Diplom differ on {name}")
        dst=TARGET/name
        if dst.exists():continue
        src=RL/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dst)
    save(WORK/"parent-and-weights.json",dict(parent_seal=digest(parent),
         sources={n:{"path":str(p),"sha256":digest(p)} for n,p in files.items()}))
    return files


def select(parent, phase):
    selection_inputs(parent)
    env=dict(os.environ,RL_REPRO_W6_STUDY=str(TARGET),DIPLOM_ROOT=str(RUNTIME))
    subprocess.run([sys.executable,"-B","-X","utf8",str(OUT/"select_again.py"),phase,"--workers","2"],env=env,check=True)


def control(parent):
    # Training may start from the frozen nominee. Verify its identity once W4's
    # development decision is available, before using any W6 official banks.
    final_parent=parent.with_name("seal.json")
    parent_decision=read(parent.parent.parent/"wave4-decision.json")
    if parent_decision["promoted"] and (not final_parent.exists() or digest(final_parent)!=digest(parent)):
        raise ValueError("Qualified W4 differs from the training parent")
    files=replacements(parent)
    directory=OUT/"full-selection"
    decision=read(directory/"wave6-decision.json")
    registration=read(directory/"wave6-candidates.json")
    # The user requested a new validation of the named opening family. Keep the gate
    # outcome in the record if it does not promote this family.
    entries=[(f,i) for f,i in registration["candidates"] if f=="opening"]
    if not entries:
        # Use the family's own training selection when it exists, even when another
        # family won a finalist slot. The registered configuration is the fallback.
        historical=read(RL/"wave6/selection.json")["id"]
        table=registration["selection"]["opening"]
        base_fit,base_pick=table["0"]
        ranked=[(pick,fit-base_fit,-int(i)) for i,(fit,pick) in table.items() if i!="0" and pick>=base_pick-1]
        entries=[("opening",-max(ranked)[2] if ranked else historical)]
    family,idx=entries[0]
    sys.path.insert(0,str(STUDY/"survey"))
    import opening_model
    old=read(RL/"wave6/selection.json")
    save(WORK/"admission.json",dict(promoted=decision["promoted"],evaluated=[family,idx],historical=old["id"],
         parent_qualified=parent_decision["promoted"],
         qualified=decision["promoted"]==[family,idx],basis="fixed opening family; no control-based selection"))
    chosen=[("wave6-control",idx)]
    if idx!=old["id"]:chosen.append(("wave6-original-config-control",old["id"]))
    original_stage=TARGET/"wave6/seal.json"
    frozen=[]
    # Freeze every requested variant before opening any official control outcomes.
    for label,choice in chosen:
        config=dict(family=family,id=choice,parameters=list(opening_model.options()[choice]),
                    decision=digest(directory/"wave6-decision.json"))
        final_spec=read(original_stage)
        descriptor=TARGET/f"wave6/selection-{choice}.json"
        if config==old:shutil.copyfile(RL/"wave6/selection.json",descriptor)
        else:save(descriptor,config)
        final_spec["files"].pop(final_spec["weights"])
        final_spec["weights"]=descriptor.name
        final_spec["files"][descriptor.name]=digest(descriptor)
        registered=TARGET/f"wave6/seal-{choice}.json"
        save(registered,final_spec)
        frozen.append((label,registered,descriptor))
    save(WORK/"registered-controls.json",{label:dict(seal=str(reg),sha256=digest(reg)) for label,reg,_ in frozen})
    for label,registered,descriptor in frozen:
        files["results/RL90-2steps/wave6/"+descriptor.name]=descriptor
        run("wave6",WORK,files,registered=registered,output_name=label)
        del files["results/RL90-2steps/wave6/"+descriptor.name]


if __name__=="__main__":
    cli=ArgumentParser();cli.add_argument("phase",choices=("prepare","pick","development","control","all"));cli.add_argument("w4_seal",type=Path)
    args=cli.parse_args()
    if args.phase=="all":
        select(args.w4_seal.resolve(),"pick")
        select(args.w4_seal.resolve(),"development")
        control(args.w4_seal.resolve())
    elif args.phase=="prepare":selection_inputs(args.w4_seal.resolve())
    elif args.phase=="control":control(args.w4_seal.resolve())
    else:select(args.w4_seal.resolve(),args.phase)
