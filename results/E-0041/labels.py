"""Recover labels from previously admitted T01 training examples only."""
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import random


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = ROOT/"results/E-0018/data/generate.py"
T01 = ROOT/"results/E-0020/train-t01"
PINS = {
    GEN: "8e7c4822f82d3f9b2624a6a806cf007a9fc6cbcd9a1e47f1dc84507b4edc8eb5",
    T01/"train.jsonl": "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
    T01/"custodian/routes.jsonl": "c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_builder():
    if sha(GEN) != PINS[GEN]:
        raise ValueError("unapproved generator")
    spec = importlib.util.spec_from_file_location("t01_training_builder",GEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tree = ast.parse(inspect.getsource(module.build))
    func = tree.body[0]
    returns = [node for node in ast.walk(func) if isinstance(node,ast.Return)]
    if len(returns)!=1 or not isinstance(returns[0].value,ast.Tuple):
        raise RuntimeError("unexpected builder source")
    # Only the return tuple gains the already computed order and locations.
    returns[0].value.elts.extend(ast.Name(id=k,ctx=ast.Load()) for k in ("needed","waypoints"))
    ast.fix_missing_locations(tree)
    fn_globals = dict(vars(module))
    exec(compile(tree,str(GEN),"exec"),fn_globals)
    return fn_globals["build"], module.Retry


def worker_init():
    global build, Retry
    build, Retry = load_builder()


def recover(pair):
    row, witness = pair
    rng = random.Random(witness["seed"])
    symbols = "".join(row["grid"])
    nf, nr = symbols.count("F"), symbols.count("R")
    item = None
    for _ in range(witness["attempt"]):
        try:
            item = build(row["family"],nf,nr,rng,frozenset())
        except Retry:
            item = None
    if item is None:
        raise ValueError(row["name"])
    data,path,_,_,sorted_kinds,kinds,points = item
    if any(data[k]!=row[k] for k in ("grid","fuel","health")):
        raise ValueError(f'geometry or resources differ on {row["name"]}')
    if list(map(list,path))!=witness["path"] or sorted(kinds)!=sorted_kinds:
        raise ValueError(f'witness or station types differ on {row["name"]}')
    if any(row["grid"][y][x]!=kind for kind,(x,y) in zip(kinds,points)):
        raise ValueError("planted site mismatch")
    return dict(name=row["name"],family=row["family"],kinds=kinds,sites=points,path=path)


def main():
    for p,want in PINS.items():
        if sha(p)!=want:
            raise ValueError(p)
    data = [json.loads(v) for v in (T01/"train.jsonl").read_text(encoding="utf-8").splitlines()]
    witnesses = {v["name"]:v for v in map(json.loads,(T01/"custodian/routes.jsonl").read_text(encoding="utf-8").splitlines())}
    assert len(data)==len(witnesses)==8000 and {v["name"] for v in data}==set(witnesses)
    out = HERE/"runs/Y01L"
    out.mkdir(parents=True,exist_ok=False)
    (out/"inputs.json").write_text(json.dumps({str(p.relative_to(ROOT)):v for p,v in PINS.items()},indent=2),encoding="utf-8")
    with ProcessPoolExecutor(max_workers=4,initializer=worker_init) as pool, (out/"labels.jsonl").open("w",encoding="utf-8") as f:
        for result in pool.map(recover,[(r,witnesses[r["name"]]) for r in data],chunksize=12):
            f.write(json.dumps(result,separators=(",",":"))+"\n")
    groups = {k:[] for k in ("fit","held","trace_fit","trace_held","g05_fit","g05_held")}
    for family in sorted({r["family"] for r in data}):
        names = sorted((r["name"] for r in data if r["family"]==family),key=lambda n:hashlib.sha256(("41001/"+n).encode()).digest())
        held,fit = names[:80],names[80:]
        for key,vals in (("fit",fit),("held",held),("trace_fit",fit[:100]),("trace_held",held[:20]),
                         ("g05_fit",fit[:20]),("g05_held",held[:5])):
            groups[key].extend(vals)
    (out/"split.json").write_text(json.dumps(groups,indent=2),encoding="utf-8")
    (out/"ready.json").write_text(json.dumps(dict(maps=8000,matches=8000,labels=sha(out/"labels.jsonl"),
                                             split=sha(out/"split.json"),source=sha(Path(__file__))),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
