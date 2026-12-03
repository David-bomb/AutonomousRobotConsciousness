"""Check the five full refits, compare the same starts, and package their audit evidence."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
from model_bundle import create, digest, materialize
from paired_results import BANKS, pair, read

HERE=Path(__file__).resolve().parent
DIP=Path("C:/Users/David/University/Diplom")
RL=DIP/"results/RL90-2steps"


def assemble():
    registrations=read(HERE/"final-inputs.json")
    if set(registrations)!={"W1","W4","W6","W9","W36"}:
        raise ValueError("Expected the five preregistered model families")
    alternatives=read(HERE/"additional-inputs.json")
    if set(alternatives)&set(registrations):raise ValueError("Ambiguous official label")
    models={};table={};archives={}
    for wave,record in {**registrations,**alternatives}.items():
        release=HERE/record["seal"];control=HERE/record["control"]
        original=RL/("wave"+record.get("family",wave)[1:]+"-control")
        new_seal=digest(release)
        for obj in (read(control/"conditions.json"),read(control/"summary.json"),*read(control/"episodes.json")):
            if obj["seal_sha256"]!=new_seal:raise ValueError(f"{wave}: official run uses a different model")
        conditions=read(control/"conditions.json")
        protocol=conditions["protocol"]
        if protocol["tries"]!=1 or protocol["health_period"]!=2 or len(protocol["move_order"])!=8:
            raise ValueError(wave)
        old_conditions=read(original/"conditions.json")
        if conditions["evaluator"]!=old_conditions["evaluator"] or conditions["physics"]!=old_conditions["physics"]:
            raise ValueError(f"{wave}: evaluator or physical simulator changed since the original run")
        for split in BANKS:
            if conditions["geometry_audit"][split]["sorted_geometry_sha256"]!=old_conditions["geometry_audit"][split]["sorted_geometry_sha256"]:
                raise ValueError(f"{wave}: bank mismatch in {split}")
        measured=pair(original,control)
        models[wave]=release
        rows={k:{"old":v["old"],"new":v["new"],"gained":len(v["gained"]),"lost":len(v["lost"]),
                 "changed_action_sequences":len(v["changed_action_sequence"])} for k,v in measured.items()}
        table[wave]=dict(seal=new_seal,original_seal=old_conditions["seal_sha256"],banks=rows,
                         control_steps=sum(v["steps"] for v in read(control/"summary.json")["banks"].values()),
                         paired=measured)
        archives[wave]=control
    bundle=HERE/"refitted-models.zip"
    if not bundle.exists():create(bundle,DIP,models.items())
    with ZipFile(bundle) as arc:
        if {w:r["sha256"] for w,r in json.loads(arc.read("models.json")).items()}!={w:digest(p) for w,p in models.items()}:
            raise ValueError("A different model bundle exists")
    for wave in models:materialize(bundle,DIP,wave)
    out=HERE/"official-runs.zip"
    proof={}
    files={}
    for wave,control in archives.items():
        for row in read(control/"episodes.json"):
            rel=Path(row["split"])/(row["id"]+".jsonl.gz")
            files[f"{wave}/{rel.as_posix()}"]=control/rel
        for name in ("episodes.json","summary.json","conditions.json"):
            files[f"{wave}/{name}"]=control/name
    if not out.exists():
        with ZipFile(out,"x",compression=ZIP_DEFLATED) as arc:
            for name,path in files.items():
                arc.write(path,name,compress_type=ZIP_STORED if name.endswith(".gz") else ZIP_DEFLATED)
    with ZipFile(out) as arc:
        if set(arc.namelist())!=set(files):raise ValueError("Wrong set of official episodes")
        for name,path in files.items():
            ref=digest(path)
            if sha256(arc.read(name)).hexdigest()!=ref:raise ValueError(name)
            proof[name]=ref
    payload=dict(models_sha256=digest(bundle),official_runs_sha256=digest(out),
                 models={k:table[k] for k in registrations},fixed_configurations={k:table[k] for k in alternatives},official_files=proof)
    dest=HERE/"results.json"
    data=(json.dumps(payload,indent=2,ensure_ascii=False)+"\n").encode()
    if dest.exists() and dest.read_bytes()!=data:raise ValueError("Different published summary exists")
    dest.write_bytes(data)
    print({w:[b["new"] for b in t["banks"].values()] for w,t in table.items()})


if __name__=="__main__":assemble()
