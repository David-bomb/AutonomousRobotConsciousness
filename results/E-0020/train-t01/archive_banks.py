"""Статическая инвентаризация архивных геометрий. Импортирует только модуль отпечатков."""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import zipfile
import zlib


HERE = Path(__file__).resolve().parent
DIPLOM = HERE.parents[2]
LAB = Path("C:/Users/David/pers_projects/Codex_research_lab")
LEGACY = DIPLOM / "RL_exps_prev/results"
HASH = re.compile(rb"[0-9a-f]{64}")
TRANSLATE = str.maketrans("ABFR", "....")


def files(root, globs):
    args = ["rg", "--files", "--hidden", str(root)]
    for glob in globs:
        args.extend(("-g", glob))
    result = subprocess.run(args, capture_output=True, check=True, encoding="utf-8")
    return sorted(map(Path, result.stdout.splitlines()))


def main():
    private = HERE / "custodian"
    private.mkdir(exist_ok=True)
    if (private / "archive-registry.json").exists():
        raise FileExistsError("Архивный реестр уже зафиксирован")
    module = DIPLOM / "results/E-0018/audit/audit_splits.py"
    assert sha256(module.read_bytes()).hexdigest() == "9e59d8410b7642ca2f743ad3bd2d83b71529cd1b7984609a49e4ca5504118075"
    spec = spec_from_file_location("walls", module)
    auditor = module_from_spec(spec)
    spec.loader.exec_module(auditor)
    registry, by_content, by_walls, translations, tokens = {}, {}, {}, {}, set()
    shapes = set()
    def shape(grid, published=None):
        walls = tuple(row.translate(TRANSLATE) for row in grid)
        key = sha256("\n".join(walls).encode("ascii")).digest()
        if key not in by_walls:
            by_walls[key] = auditor.shape(walls)
        value = by_walls[key]
        if published:
            assert HASH.fullmatch(published.encode()) and translations.setdefault(published, value) == value
        return value

    def register(loc, digest, kind, values):
        vals = list(values)
        if not vals:
            return
        keys = set(vals)
        assert all(HASH.fullmatch(k.encode("ascii")) for k in keys)
        (tokens if kind == "published" else shapes).update(keys)
        registry[loc] = {"sha256":digest,"records":len(vals),"unique":len(keys),"kind":kind,
                         "index_sha256":sha256(("\n".join(sorted(keys))+"\n").encode()).hexdigest()}
        by_content[digest] = loc

    def read_blob(loc, raw):
        digest = sha256(raw).hexdigest()
        if digest in by_content:
            registry[loc] = dict(registry[by_content[digest]], alias=by_content[digest])
            return
        name = loc.lower()
        if name.endswith(".txt"):
            lines = raw.splitlines()
            if lines and HASH.fullmatch(lines[0]):
                register(loc,digest,"published",(k.decode("ascii") for k in lines))
        elif name.endswith(".jsonl"):
            stream = BytesIO(raw)
            first = stream.readline()
            if not first.strip():
                return
            row = json.loads(first)
            if not isinstance(row,dict):
                return
            if "grid" in row or "lines" in row:
                register(loc,digest,"grids",(shape(r["grid"] if "grid" in r else r["lines"][2:],r.get("geometry"))
                                            for r in map(json.loads,raw.splitlines()) if isinstance(r,dict)))
            elif isinstance(row.get("geometry"),str) and HASH.fullmatch(row["geometry"].encode()):
                register(loc,digest,"published",(r["geometry"] for r in map(json.loads,raw.splitlines())))
        elif name.endswith(".bin") and raw[:4] == b"TOP3":
            stream = BytesIO(raw[4:])
            n, = struct.unpack("<I",stream.read(4))
            keys = []
            for _ in range(n):
                w,h,_,_ = stream.read(4)
                board = stream.read(w*h)
                assert len(board)==w*h and set(board) <= {0,1}
                keys.append(shape([board[i:i+w].translate(bytes.maketrans(b"\x00\x01",b"#.")).decode()
                                   for i in range(0,len(board),w)]))
            assert not stream.read(1)
            register(loc,digest,"grids",keys)
        elif name.endswith(".json"):
            # Статические справочники геометрии, включая старые ARC и реестры в zip.
            obj = json.loads(raw)
            found = []
            def walk(x, field=""):
                if isinstance(x,dict):
                    for k,v in x.items():
                        walk(v,k if field not in ("geometries","splits") else field)
                elif isinstance(x,list):
                    for v in x:
                        walk(v,field)
                elif isinstance(x,str) and field in ("geometry","geometries","splits") and HASH.fullmatch(x.encode()):
                    found.append(x)
            walk(obj)
            register(loc,digest,"published",found)

    def wanted(name):
        p = Path(name)
        return (p.suffix in (".jsonl",".txt",".zip") or (p.suffix==".bin" and "maps" in p.name) or
                p.suffix==".json" and (p.stem in ("prior-training","bank","banks","split","splits") or
                                          "diagnosis" in p.stem or "geometr" in p.stem))

    def read_zip(label, archive):
        for item in archive.infolist():
            if not item.is_dir() and wanted(item.filename):
                child = label+"!"+item.filename
                data = archive.read(item)
                if item.filename.lower().endswith(".zip"):
                    with zipfile.ZipFile(BytesIO(data)) as nested:
                        read_zip(child,nested)
                else:
                    read_blob(child,data)

    for p in files(LEGACY,["*.jsonl","*.txt","*.zip","*maps*.bin","*diagnosis*.json","*geometr*.json","bank.json","banks.json","prior-training.json"]):
        label = p.relative_to(DIPLOM).as_posix()
        if p.suffix==".zip":
            with zipfile.ZipFile(p) as arc:
                read_zip(label,arc)
        else:
            read_blob(label,p.read_bytes())
    print("JSONL, реестры и архивы обработаны", len(registry), flush=True)

    # Первая Diverse и части обеих редакций, в том числе исходные карты семейства blocks.
    for p in files(LAB / "projects/diverse-maps-100",["maps.jsonl","diverse-100.jsonl"]):
        read_blob("lab/"+p.relative_to(LAB).as_posix(),p.read_bytes())
    for p in (DIPLOM/"results/ARC-dot/source").rglob("*diagnosis.json"):
        read_blob(p.relative_to(DIPLOM).as_posix(),p.read_bytes())
    for p in sorted((DIPLOM/"results/E-0019/holdout/batch-0000").glob("*.jsonl")):
        if p.name in ("dev.jsonl","train.jsonl","versioned.jsonl"):
            read_blob(p.relative_to(DIPLOM).as_posix(),p.read_bytes())

    for relative in ("E-0012/corpus.sqlite","E-0016/factorial/train-dev.sqlite"):
        p = LEGACY / relative
        digest = sha256(p.read_bytes()).hexdigest()
        db = sqlite3.connect(p.as_uri()+"?mode=ro",uri=True)
        try:
            # Читаем геометрию каждого сценария из BLOB без выполнения архивного кода.
            for (split,) in db.execute("SELECT DISTINCT split FROM geoms ORDER BY split"):
                values = []
                for published,blob in db.execute("SELECT hash,data FROM geoms WHERE split=? ORDER BY idx",(split,)):
                    pack = json.loads(zlib.decompress(blob))
                    layouts = {tuple(row.translate(TRANSLATE) for row in case["source"].splitlines()[2:]) for case in pack}
                    assert len(layouts) == 1
                    values.append(shape(next(iter(layouts)),published))
                register(p.relative_to(DIPLOM).as_posix()+"#"+split,digest,"database_grids",values)
        finally:
            db.close()
        assert sha256(p.read_bytes()).hexdigest() == digest
    recovered = {translations[k] for k in tokens if k in translations}
    # Старые четырёхсемейные банки ARC имеют ровно одну стену рамки благодаря
    # посещению всех нечётных узлов. Это та же конвенция, что у auditor.shape.
    # Для опубликованных старых индексов сохраняем также исходный хеш.
    unresolved = tokens - translations.keys()
    shapes.update(tokens)
    shapes.update(recovered)
    index = ("\n".join(sorted(shapes))+"\n").encode()
    summary = dict(source_files=registry, sources=len(registry), counts=Counter(r["kind"] for r in registry.values()),
                   combined_fingerprints=len(shapes), published_without_companion_grid=len(unresolved),
                   archived_index_sha256=sha256(index).hexdigest(),
                   unresolved_index_sha256=sha256(("\n".join(sorted(unresolved))+"\n").encode()).hexdigest(),
                   legacy_generator="results/ARC-dot/source/ARC-stress-100/make_hard_maps.py",
                   legacy_generator_sha256=sha256((DIPLOM/"results/ARC-dot/source/ARC-stress-100/make_hard_maps.py").read_bytes()).hexdigest())
    (private/"archive-fingerprints.txt").write_bytes(index)
    (private/"archive-unmapped.txt").write_bytes(("\n".join(sorted(unresolved))+"\n").encode())
    (private/"archive-registry.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Архивные источники",len(registry),"объединённые отпечатки",len(shapes),"только опубликованные",len(unresolved))


if __name__=="__main__":
    main()
