from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def get(p):
    return json.loads(p.read_bytes())

def main():
    checkpoints=("u08","u16","u24")
    scores={i:get(HERE/f"D01-{i}-end.json")["score"] for i in checkpoints}
    chosen=max(checkpoints,key=scores.get)
    ds=get(HERE/f"D01-{chosen}-start.json")
    measured=ds["config"]
    for k in ("mask","gate"):
        assert sha(HERE/measured[k])==measured[k+"_sha"]
    combined=HERE/"F01.pt"
    with combined.open("xb") as f:
        torch.save({k:torch.load(HERE/measured[k],map_location="cpu",weights_only=True)
                    for k in ("mask","gate")},f)
    files=[HERE/"frozen80.py",HERE/"sensor_policy.py",combined,ROOT/"results/E-0018/policy.py",
           ROOT/"results/E-0021/conditional/runs/G05-u12.pt"]
    files += [ROOT/"results/E-0021/conditional/guarded"/(s+".py") for s in ("policy_impl","direction_base","route_base")]
    refs=HERE/f"D01-{chosen}.jsonl"
    runtime={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    for path,digest in ds["sources"].items():
        assert sha(ROOT/path)==digest
    runner=HERE/"evaluation/replay_pinned.py"
    pin=dict(experiment="E-0080",run="F01",module="frozen80.py",weights=combined.name,
             reference=refs.name,reference_sha256=sha(refs),runtime=runtime,runner_sha256=sha(runner),
             checkpoint=chosen,scores=scores,score=scores[chosen],mode="joint-FR-gate",
             mask_sha256=measured["mask_sha"],gate_sha256=measured["gate_sha"],
             dev_sha256="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")
    archive=HERE/"F01-source.zip"
    all_files=set(files)|{ROOT/s for s in ds["sources"]}
    all_files.update([refs,runner,HERE/"S01-both.pt",HERE/measured["gate"],HERE/f"D01-{chosen}-end.json"])
    with ZipFile(archive,"x",compression=ZIP_DEFLATED) as z:
        for p in sorted(all_files):
            z.write(p,p.relative_to(ROOT))
    pin["snapshot_sha256"]=sha(archive)
    with (HERE/"handoff.tmp").open("x",encoding="utf-8") as f:
        json.dump(pin,f,ensure_ascii=False,indent=2)
    (HERE/"handoff.tmp").rename(HERE/"handoff.json")
    print(chosen,scores,sha(combined),sha(refs),flush=True)

if __name__=="__main__":
    main()

