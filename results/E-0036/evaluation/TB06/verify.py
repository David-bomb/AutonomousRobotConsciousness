"""TB06. Запустить закреплённый replay_dev и независимо сверить его первичные записи."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sys


OUT = Path(__file__).resolve().parent
BRANCH = OUT.parents[1]
ROOT = BRANCH.parents[1]
FROZEN = BRANCH / "runs/TB03t/step-10.pt"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
REFERENCE = BRANCH / "runs/TB04/episodes.jsonl"
RUN = BRANCH / "runs/TB06"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(name,obj):
    with (OUT/name).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write("\n")


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def activate_file_checks():
    opened = Counter()
    allowed = {DEV,REFERENCE,FROZEN,BRANCH/"runs/TB04/manifest.json",BRANCH/"runs/TB04/summary.json"}
    def observe(event,args):
        if event != "open" or not isinstance(args[0],str):
            return
        path = Path(args[0])
        if not path.is_absolute():
            path = Path.cwd()/path
        if path.suffix not in (".pt",".jsonl",".npz",".json") or not path.is_relative_to(ROOT/"results"):
            return
        if path.is_relative_to(RUN):
            return
        if path not in allowed:
            raise RuntimeError(f"Файл вне входов TB06: {path}")
        opened[path.relative_to(ROOT).as_posix()] += 1
    sys.addaudithook(observe)
    return opened


def replay():
    expected={
        BRANCH/"source-lock.json":"e2e6865bb83aa754dd1e61e118cb8b6f1abc88d2a96f02fe242412b37442f4d8",
        BRANCH/"replay_dev.py":"ccfc3347a11e373c69a0ea90df830738bc76db44d478614e1c3c9d3cb314e5de",
        BRANCH/"runs/TB04/manifest.json":"d98b431a4652d8942da8d15420b63bc58c37d2f9161da9445a312161a74645f4",
        BRANCH/"runs/TB04/summary.json":"0f6b4f76680a2290a63cc495b07faeca7b7cbe46e8a94ab37d0851460f365843",
        FROZEN:"bb569be88683a209dff878f6edd3e8e925905ee22187cc8a5750ee5dc2413c76",
        REFERENCE:"acbd8d68944db9c12be7e1c329853aafba3b78c928cc9bc27f43db52ff376448",
        DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}
    assert not RUN.exists()
    for path,h in expected.items():
        assert sha(path)==h,path
    sources=json.loads((BRANCH/"source-lock.json").read_bytes())
    assert all(sha(ROOT/name)==h for name,h in sources.items())
    assert sources==json.loads((BRANCH/"runs/TB04/manifest.json").read_bytes())["source"]
    write("registered.json",dict(run="TB06",utc=datetime.now(timezone.utc).isoformat(),
         method="Один полный запуск неизменённого replay_dev.main на E-0018 dev. Требуется совпадение каждой команды, длины и терминала по всем 100 различным картам.",
         input_sha256={p.relative_to(ROOT).as_posix():h for p,h in expected.items()},
         actor_and_environment_sources=sources, verifier_sha256=sha(Path(__file__))))
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.path.insert(0,str(BRANCH))
    opened=activate_file_checks()
    import replay_dev
    assert Path(replay_dev.__file__).resolve()==BRANCH/"replay_dev.py"
    replay_dev.main()
    assert "teacher" not in sys.modules
    # Эти файлы пишет только проверяющий. audit hook наблюдает весь вызов оригинального раннера.
    attestation=dict(opened,teacher_imported=False)
    with (RUN/"observed-inputs.json").open("x",encoding="utf-8") as f:
        json.dump(attestation,f,indent=2)


def compare():
    reg=json.loads((OUT/"registered.json").read_bytes())
    assert all(sha(ROOT/p)==h for p,h in reg["input_sha256"].items())
    assert all(sha(ROOT/p)==h for p,h in reg["actor_and_environment_sources"].items())
    assert sha(Path(__file__))==reg["verifier_sha256"]
    observed,ref,dev=rows(RUN/"episodes.jsonl"),rows(REFERENCE),rows(DEV)
    assert len(observed)==len(ref)==len(dev)==100
    names={r["name"] for r in dev}
    assert len(names)==100 and all({r["name"] for r in bank}==names for bank in (ref,observed))
    reference={r["name"]:r for r in ref}
    families={r["name"]:r["family"] for r in dev}
    groups={f:{"maps":0,"success":0} for f in set(families.values())}
    statuses=Counter()
    matched=Counter()
    differences=[]
    steps=0
    for r in observed:
        name=r["name"]
        row=reference[name]
        assert len(r["moves"])==r["steps"] and set(r["moves"])<=set("01234567")
        for field in ("moves","steps","status"):
            matched[field]+=int(r[field]==row[field])
            if r[field]!=row[field]:
                differences.append(dict(name=name,field=field))
        statuses[r["status"]]+=1
        steps+=r["steps"]
        groups[families[name]]["maps"]+=1
        groups[families[name]]["success"]+=int(r["status"]=="SUCCESS")
    assert all(g["maps"]==10 for g in groups.values())
    for filename in ("episodes.jsonl","summary.json","inputs.json","observed-inputs.json"):
        dest=OUT/filename
        assert not dest.exists()
        shutil.copyfile(RUN/filename,dest)
        assert sha(dest)==sha(RUN/filename)
    assert json.loads((OUT/"summary.json").read_bytes())["success"]==statuses["SUCCESS"]
    write("result.json",dict(run="TB06",dev_maps=len(names),matched=dict(matched),differences=differences,
          physical_commands=steps,statuses=dict(statuses),by_family=dict(sorted(groups.items())),
          weights_sha256=sha(FROZEN),reference_sha256=sha(REFERENCE),dev_sha256=sha(DEV),
          trace_sha256=sha(OUT/"episodes.jsonl"),registration_sha256=sha(OUT/"registered.json"),
          observed_input_sha256=sha(OUT/"observed-inputs.json")))
    print(dict(matched),dict(statuses),steps,sha(OUT/"episodes.jsonl"))
    assert not differences


if __name__=="__main__":
    {"replay":replay,"compare":compare}[sys.argv[1]]()
