"""Фиксация единственного кандидата по правилу D01 до повтора проверяющим."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def content(p):
    return json.loads(p.read_bytes())

def main():
    stats = {m:content(HERE/f"D01-{m}-cycle-score.json") for m in ("P","H")}
    mode = max(("H","P"), key=lambda m:stats[m]["success"])
    weight = HERE/stats[mode]["weights"]
    assert sha(weight) == stats[mode]["sha256"]
    source = f'''"""Замороженный детерминированный актор E74. Один BlindView на шаг."""
import torch
from ports import Actor, PortNet


def load_policy(weights):
    net = PortNet()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return Actor(net.eval(), "{mode}", "cycle").choose
'''
    wrapper = HERE/"frozen_actor.py"
    with wrapper.open("x", encoding="utf-8", newline="\n") as f:
        f.write(source)
    pinned = content(HERE/"D01-after-started.json")["source"]
    assert all(sha(ROOT/k) == v for k,v in pinned.items())
    runtime = {Path(k).as_posix():v for k,v in pinned.items() if k.startswith("results") and
               Path(k).name not in ("series.py","pilot.py")}
    runtime.update({p.relative_to(ROOT).as_posix():sha(p) for p in (weight,wrapper)})
    ref = HERE/f"D01-{mode}-cycle.jsonl"
    runner = HERE/"evaluation/replay_pinned.py"
    pin = dict(experiment="E-0074",run="V01",module=wrapper.name, weights=weight.name,
               reference=ref.name,reference_sha256=sha(ref),runtime=runtime,
               runner_sha256=sha(runner),mode=mode,score=stats[mode]["success"],
               dev_sha256="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")
    snapshot = HERE/"V01-source.zip"
    with ZipFile(snapshot,"x",compression=ZIP_DEFLATED) as z:
        for key in sorted({Path(k).as_posix() for k in pinned} | set(runtime)):
            z.write(ROOT/key,key)
        for file in (ref, HERE/f"D01-{mode}-cycle-score.json", runner):
            z.write(file,file.relative_to(ROOT))
    pin["snapshot_sha256"] = sha(snapshot)
    # Публикуется после полного создания комплекта.
    tmp = HERE/"handoff.tmp"
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(pin,f,ensure_ascii=False,indent=2)
    tmp.rename(HERE/"handoff.json")
    print(mode, pin["score"], sha(weight), sha(wrapper), sha(snapshot), sha(ref))

if __name__ == "__main__":
    main()

