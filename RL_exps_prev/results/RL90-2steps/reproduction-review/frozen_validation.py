"""Create an isolated registered runtime, load refitted artifacts and run the ordinary four banks."""
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

BASE=Path(__file__).resolve().parent
DIP=Path("C:/Users/David/University/Diplom")
RL=DIP/"results/RL90-2steps"


def digest(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stage_inputs(wave, work, new_files):
    stage=work/"runtime"
    source_dir=RL/wave
    spec=read(source_dir/"seal.json")
    dest_dir=stage/source_dir.relative_to(DIP)
    for slot in ("files","extra_train","parent_files"):
        for name,expected in spec.get(slot,{}).items():
            original=((DIP if slot=="parent_files" else source_dir)/name).resolve()
            relative=original.relative_to(DIP)
            if digest(original)!=expected:raise ValueError(f"Registered input differs: {original}")
            source=new_files.get(relative.as_posix(),original)
            dst=stage/relative
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                try:
                    os.link(source,dst)
                except PermissionError:
                    shutil.copyfile(source,dst)
            new_sha=digest(dst)
            if new_sha!=digest(source):raise RuntimeError(f"Staging conflict: {dst}")
            spec[slot][name]=new_sha
    original_spec=source_dir/"seal.json"
    registered=dest_dir/"seal.json"
    data=original_spec.read_bytes() if spec==read(original_spec) else (json.dumps(spec,sort_keys=True,indent=2)+"\n").encode()
    if registered.exists():
        if registered.read_bytes()!=data:raise ValueError("Existing reproduction has a different seal")
    else:registered.write_bytes(data)
    return registered


def run(wave, work, new_files, *, registered=None, output_name=None,runtime_root=None):
    if registered is None:
        registered=stage_inputs(wave,work,new_files)
    stage=runtime_root or work/"runtime"
    original_spec=RL/wave/"seal.json"
    # Hard links to shared inputs are read-only by convention. Native evaluation writes
    # only to the separate output. It has no path to any original per-map action tapes.
    output=work/(output_name or (wave+"-control"))
    audit=RL/"verify/evaluate.py"
    subprocess.run([sys.executable,"-B","-X","utf8",str(audit),"final","--workers","2","--seal",str(registered),
                    "--seal-sha256",digest(registered),"--output",str(output)],
                   check=True,env=dict(os.environ,DIPLOM_ROOT=str(stage)))
    reference=RL/(wave+"-control")
    def episodes(root):
        return {(r["split"],r["id"]):r for r in read(root/"episodes.json")}
    old,new=episodes(reference),episodes(output)
    if old.keys()!=new.keys() or len(new)!=400:raise ValueError("Incomplete control")
    outcomes=[];traces=[];steps=0
    for key in new:
        r=new[key];prior=old[key];split,uid=key
        if any(r.get(k)!=prior.get(k) for k in ("geometry","initial","final","labels","actions_sha256")):outcomes.append(key)
        n=Path(split)/(uid+".jsonl.gz")
        with gzip.open(output/n,"rb") as a,gzip.open(reference/n,"rb") as b:
            ah,bh=json.loads(next(a)),json.loads(next(b))
            # A changed seal identifies the new candidate; every physical field and score
            # is compared independently of that identifier.
            ah.pop("seal_sha256",None);bh.pop("seal_sha256",None)
            if ah!=bh or a.read()!=b.read():traces.append(key)
        steps+=r["final"]["steps"]
    check=dict(banks=read(output/"summary.json")["banks"],episodes=len(new),steps=steps,
               differing_outcomes_or_actions=outcomes,differing_step_logs=traces,
               original_seal=digest(original_spec),new_seal=digest(registered),
               reloaded_weights={n:digest(path) for n,path in new_files.items()},
               summaries_identical=read(output/"summary.json")==read(reference/"summary.json"))
    (work/(output.name+"-check.json")).write_text(json.dumps(check,indent=2)+"\n",encoding="utf8")
    print(wave,check["banks"],"differing games",len(outcomes),"differing score tapes",len(traces),flush=True)
    return check
