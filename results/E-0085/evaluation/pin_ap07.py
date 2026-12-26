"""Заморозить исходные байты, выбор и первичную сотню до независимых поездок."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
DEV=ROOT/"results/E-0018/data/dev.jsonl"
FIELDS=("name","family","status","success","steps","moves","refuels","repairs")
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def get(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]

def main():
    directory=BR/"runs/AP06-joint"
    recorded=rows(directory/"scores.jsonl")
    assert len(recorded)==3
    assert sha(DEV)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    cases=rows(DEV)
    names={r["name"] for r in cases}
    candidates=[]
    for epoch in (12,24,48):
        tag=f"rl-{epoch:02d}"
        path=directory/(tag+".jsonl")
        streams=rows(path)
        assert len(streams)==100 and {r["name"] for r in streams}==names
        assert all(r["steps"]==len(r["moves"]) and (r["status"]=="SUCCESS")==r["success"] for r in streams)
        wins=sum(int(r["success"]) for r in streams)
        win_steps=sum(r["steps"]*r["success"] for r in streams)
        proof,=[r for r in recorded if r["tag"]==tag]
        assert (wins,win_steps)==(proof["success"],proof["win_steps"])
        candidates.append(dict(epoch=epoch,wins=wins,winning_steps=win_steps,reference=path.name))
    chosen=min(candidates,key=lambda r:(-r["wins"],r["winning_steps"],r["epoch"]))
    chosen_weight=directory/"frozen.pt"
    epoch=chosen["epoch"]
    src=BR/f"runs/AP05t-joint/rl-{epoch:02d}.pt"
    assert sha(src)==sha(chosen_weight)==get(directory/"selection.json")["sha"]
    ref=directory/chosen["reference"]
    assert get(directory/"selection.json")["update"]==epoch
    pinned=get(directory/"pins.json")["files"]
    common=ROOT/"results/E-0085/common85.py"
    actor=ROOT/"results/E-0085/addressed85.py"
    runtime=[common,actor,chosen_weight,ROOT/"results/E-0018/policy.py",ROOT/"results/E-0047/policy_impl.py"]
    runtime += [ROOT/"results/E-0078"/(n+".py") for n in ("mass_policy","service_expert","guard_base","direction_base","route_base")]
    physics=[ROOT/"maze"/(n+".py") for n in ("levels","grid","environment","memory","interface")]
    # При пересмотре автора сохраняется конкретный прогон и его собственные pin.
    norm={Path(k).as_posix():v for k,v in pinned.items()}
    for p in runtime+physics:
        if p!=chosen_weight:
            assert sha(p)==norm[p.relative_to(ROOT).as_posix()],p
    refsha=sha(ref)
    bundle=HERE/"AP07-source.zip"
    with ZipFile(bundle,"x",compression=ZIP_DEFLATED) as z:
        for p in runtime+physics+[directory/"selection.json",ref,HERE/"replay_ap07.py"]:
            z.write(p,p.relative_to(ROOT))
    pin=dict(candidates=candidates,selection=chosen,source_zip_sha256=sha(bundle),runtime={
         p.relative_to(ROOT).as_posix():sha(p) for p in runtime},physics={
         p.relative_to(ROOT).as_posix():sha(p) for p in physics},reference=ref.relative_to(ROOT).as_posix(),
         reference_sha256=refsha,weight=chosen_weight.relative_to(ROOT).as_posix(),weight_sha256=sha(chosen_weight),
         dev_sha256=sha(DEV),runner_sha256=sha(HERE/"replay_ap07.py"))
    with (HERE/"AP07-pins.json").open("x",encoding="utf-8") as f:
        json.dump(pin,f,indent=2)
    print(chosen,pin["weight_sha256"],refsha)
if __name__=="__main__":
    main()

