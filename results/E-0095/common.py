"""Выборки E-0095 и журнал. Оценочные карты открываются только по назначению."""
import hashlib
import json
import os
from uuid import uuid4
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / "results/E-0094"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
VALID = ROOT / "results/E-0020/split/validation-100.jsonl"
VALID_HASH = "a68db774fa4cc01b436c745358880e1a13b2a58a70645e20645dd6742c8e929b"
JOURNAL = ROOT / "docs/experiments/journal.md"
for path in (ROOT, LEGACY):
    sys.path.insert(0, str(path))

SIZES = ((16,32,80),(16,32,64,120),(18,36,80,160),(20,40,80,160),
         (20,40,80,180),(20,50,100,200))
VAL_N = (16,16,18,20,20,10)
SEED = 95002
BUDGET = 65536

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def read(path):
    return json.loads(path.read_bytes())

def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]

def finish_tail(stream,path):
    """Only an unterminated final record is recoverable. Keep its bytes on failure."""
    stream.seek(0,os.SEEK_END)
    if not stream.tell():
        return
    stream.seek(-1,os.SEEK_END)
    if stream.read(1)==b"\n":
        return
    stream.seek(0)
    for line in stream:
        if line.endswith(b"\n"):
            json.loads(line)
    try:
        json.loads(line)
    except (json.JSONDecodeError,UnicodeDecodeError):
        with path.with_name(f"{path.name}.partial-{uuid4().hex}").open("xb") as out:
            out.write(line)
            out.flush()
            os.fsync(out.fileno())
        stream.truncate(stream.tell()-len(line))
        stream.seek(0,os.SEEK_END)
    else:
        stream.write(b"\n")


def resume_lines(path):
    if path.exists():
        with path.open("rb+") as stream:
            finish_tail(stream,path)
        return lines(path)
    return []


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    data=json.dumps(record,ensure_ascii=False,separators=(",",":")).encode("utf-8")
    with path.open("a+b") as file:
        finish_tail(file,path)
        file.write(data+os.linesep.encode())


def journal_row(record):
    return (f"| {record['run']} · {record['time'][:16]} | {record['action']} | E-0095 | "
            f"{record['summary']} | [Данные](../../results/E-0095/{record['artifact']}) |")


def append_journal(row):
    source = JOURNAL.read_text(encoding="utf-8")
    split = "\n## Запуски новой серии"
    if source.count(split) != 1:
        raise ValueError("Missing or ambiguous E-0095 journal boundary")
    before, after = source.split(split)
    temp = JOURNAL.with_suffix(".md.c95.tmp")
    temp.write_text(before.rstrip()+"\n"+row+"\n"+split+after, encoding="utf-8")
    temp.replace(JOURNAL)


def event(run, action, summary, artifact):
    when = datetime.now(timezone(timedelta(hours=3))).isoformat(timespec="seconds")
    record = dict(time=when, run=run, action=action, summary=summary,
                  artifact=artifact.relative_to(HERE).as_posix())
    append(HERE/"events.jsonl", record)
    append_journal(journal_row(record))


def registration(root, rid, purpose, info):
    return dict(id=rid, purpose=purpose, matrix=digest(root/"matrix.json"),
                bank=digest(root/"data/manifest.json"), **info)


def evaluation_info(rows, weights):
    return dict(weights=digest(weights), seed=SEED, device="cuda:0",
                maps=[r["name"] for r in rows], decision=f"Одна жадная поездка на каждой из {len(rows)} карт.")


def nomination_for(root, block, eligible, inference, validation):
    chosen=min(eligible,key=lambda a:(-a["score"],a["collisions"],a["id"]))
    return dict(candidate=chosen,block=block,eligible=eligible,
                inference=digest(inference),validation=validation,matrix=digest(root/"matrix.json"))


def matrix_settings():
    """Build the expected settings without registering or running the experiment."""
    from learning import FREQUENCY, LANES, ROLLOUT, WARMUP, configurations
    files=[HERE/name for name in ("common.py","learning.py","runtime.py","series.py","bank.py","qa.py")]
    files.extend([LEGACY/"episodes.py",LEGACY/"policy_impl.py",ROOT/"results/E-0018/policy.py"])
    files.extend(ROOT/"maze"/(name+".py") for name in ("environment","memory","grid","levels","interface"))
    if read(HERE/"qa.json")["device"]!="cuda:0":
        raise ValueError("Unexpected matrix device")
    return dict(seed=SEED,bank=digest(HERE/"data/manifest.json"),qa=digest(HERE/"qa.json"),
                cuda=read(HERE/"qa.json")["gpu"],code={str(p.relative_to(ROOT)):digest(p) for p in files},
                reward="finish-v1",gamma=1.,grad_clip=1.,lanes=LANES,rollout=ROLLOUT,
                warmup=WARMUP,update_every=FREQUENCY,budget=BUDGET,common_seed=SEED,
                near="half additional stage-1 draws prefer near during first 8192 commands",
                schedule="70/30 by episode in groups of ten after stage 1; round-robin shuffled maps",
                fresh="fresh complete rides; PPO three epochs, REINFORCE one aggregate update",
                baselines="previous fresh batch mean; divide by max(.01, current return standard deviation)",
                official_sha256=VALID_HASH,configs=configurations())


def verified_matrix():
    """The driver and the closing report must accept the same exact source revisions."""
    path=HERE/"matrix.json"
    if not path.is_file():
        raise ValueError("Missing registered E-0095 matrix")
    registered=read(path)
    current=matrix_settings()
    amendment=HERE/"cohort-recheck.json"
    if amendment.exists():
        cohort=read(amendment)
        revision=read(HERE/"qualification-revision.json")
        recovery=read(HERE/"decision-recheck.json")
        if (cohort["matrix"]!=digest(path) or cohort["guard"]!=digest(HERE/"block_restore.py")
                or recovery["previous"]!=digest(HERE/"qualification-revision.json")
                or recovery["before"]!=revision["series.py"]["after"]
                or cohort["previous"]!=digest(HERE/"decision-recheck.json")
                or cohort["before"]!=recovery["after"]):
            raise ValueError("Invalid E-0095 matrix revision chain")
        allowed={"runtime.py":revision["runtime.py"],"common.py":cohort["common"],
                 "series.py":dict(before=revision["series.py"]["before"],after=cohort["after"])}
        for name,pair in allowed.items():
            key=str((HERE/name).relative_to(ROOT))
            if registered["code"].get(key)!=pair["before"] or current["code"].get(key)!=pair["after"]:
                raise ValueError(f"Unregistered E-0095 source change: {name}")
            current["code"][key]=pair["before"]
    if current!=registered:
        raise RuntimeError("Matrix or source drift. Reconcile before resuming.")
    return registered
