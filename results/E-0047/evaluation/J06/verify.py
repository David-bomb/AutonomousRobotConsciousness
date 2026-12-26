"""Independent one-shot E47 J06 on the fixed 100-map E18 development bank."""
from collections import Counter
import hashlib,json,os,sys,time,traceback
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
OUT=Path(__file__).resolve().parent
PROJECT=OUT.parents[1];ROOT=PROJECT.parents[1]
sys.path[:0]=[str(PROJECT),str(ROOT/"results/E-0018"),str(ROOT)]
import torch
from policy_impl import load_policy
from policy import MOVES,BlindView
from maze.environment import Environment,Status
from maze.levels import Level


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    before=time.perf_counter();torch.set_num_threads(1)
    bank=ROOT/"results/E-0018/data/dev.jsonl"
    weights=PROJECT/"runs/J05/frozen.pt";ref=PROJECT/"runs/J05/rl-48.jsonl"
    assert sha(bank)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    assert sha(weights)=="bdb9b224888c0653c14b4898d26546d67275970a4e8284b9599d2863cfba2bdf"
    code=json.loads((PROJECT/"runs/J05/inputs.json").read_bytes())["code"]
    public={n:sha(PROJECT/n) for n in ("policy_impl.py","guard_base.py","direction_base.py","route_base.py")}
    assert all(v==code[k] for k,v in public.items())
    runtime={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/"results/E-0018/policy.py",
             *(ROOT/"maze"/(n+".py") for n in ("environment","memory","levels","grid","interface"))]}
    save(OUT/"inputs.json",dict(dev=sha(bank),weights=sha(weights),reference=sha(ref),public=public,runtime=runtime,
            verifier=sha(Path(__file__)),python=sys.version,torch=torch.__version__,threads=1))
    cases=[json.loads(l) for l in bank.read_bytes().splitlines()]
    assert len({r["name"] for r in cases})==len(cases)==100
    actual=[]
    with (OUT/"dev.jsonl").open("x",encoding="utf-8") as file:
        for c in cases:
            level=Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]]))
            env=Environment(level);actor=load_policy(weights);moves=[]
            while env.status is Status.RUNNING:
                action=actor(BlindView.observe(env.view));moves.append(str(MOVES.index(action)));env.step(action)
            row=dict(name=c["name"],family=c["family"],status=env.status.name,
                     success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,repairs=env.repairs,moves="".join(moves))
            actual.append(row);file.write(json.dumps(row,ensure_ascii=False)+"\n");file.flush()
    expected=[json.loads(l) for l in ref.read_bytes().splitlines()]
    assert len(expected)==100 and len({r["name"] for r in expected})==100
    by={r["name"]:r for r in expected}
    diff=[dict(name=r["name"],fields=[k for k in r if r[k]!=by[r["name"]][k]]) for r in actual if r!=by[r["name"]]]
    result=dict(n=len(actual),score=sum(r["success"] for r in actual),success_steps=sum(r["steps"] for r in actual if r["success"]),
            all_commands=sum(r["steps"] for r in actual),statuses=dict(Counter(r["status"] for r in actual)),differences=diff,
            same_order=[r["name"] for r in expected]==[r["name"] for r in actual],byte_identical=sha(OUT/"dev.jsonl")==sha(ref),
            original_sha=sha(ref),replayed_sha=sha(OUT/"dev.jsonl"),seconds=time.perf_counter()-before,
            families={f:sum(r["success"] for r in actual if r["family"]==f) for f in sorted({r["family"] for r in actual})})
    save(OUT/"result.json",result);print(result,flush=True)
    if diff or not result["same_order"]:raise ValueError("J06 mismatch")


if __name__=="__main__":
    try:main()
    except Exception:
        (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
