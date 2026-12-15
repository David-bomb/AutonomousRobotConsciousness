"""Выборки E-0095 и журнал. Оценочные карты открываются только по назначению."""
import hashlib
import json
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

def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, separators=(",",":")) + "\n")

def event(run, action, summary, artifact):
    when = datetime.now(timezone(timedelta(hours=3))).isoformat(timespec="seconds")
    append(HERE/"events.jsonl", dict(time=when, run=run, action=action, summary=summary,
                                      artifact=artifact.relative_to(HERE).as_posix()))
    source = JOURNAL.read_text(encoding="utf-8")
    split = "\n## Запуски новой серии"
    assert source.count(split) == 1
    before, after = source.split(split)
    row = f"| {run} · {when[:16]} | {action} | E-0095 | {summary} | [Данные](../../results/E-0095/{artifact.relative_to(HERE).as_posix()}) |"
    temp = JOURNAL.with_suffix(".md.c95.tmp")
    temp.write_text(before.rstrip()+"\n"+row+"\n"+split+after, encoding="utf-8")
    temp.replace(JOURNAL)
