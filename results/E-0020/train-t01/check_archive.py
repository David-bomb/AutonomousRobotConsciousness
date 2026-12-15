"""Проверить смысл старых SHA и дополнить индекс картами внутри JSON-документов."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import zipfile

from prepare_t01 import DIPLOM, HERE, PRIVATE, digest, inputs


def extra_grids(auditor):
    files, keys, payloads = {}, set(), {}
    marker = re.compile(rb'"(?:grid|lines|layout|board)"\s*:\s*\[')
    def scan(name, raw):
        if not marker.search(raw):
            return
        sha = sha256(raw).hexdigest()
        if sha in payloads:
            if payloads[sha]:
                files[name] = dict(files[payloads[sha]], alias=payloads[sha])
            return
        found = []
        def walk(data):
            if isinstance(data,dict):
                for field,value in data.items():
                    if field in ("grid","lines","layout","board") and isinstance(value,list) and value and isinstance(value[0],str):
                        rows = value[2:] if field=="lines" else value
                        if rows and all(isinstance(s,str) and s and len(s)==len(rows[0]) and not set(s)-set("#.ABFR") for s in rows):
                            if any(set(s)-{"#"} for s in rows):
                                found.append(auditor.shape(rows))
                    elif isinstance(value,(list,dict)):
                        walk(value)
            elif isinstance(data,list):
                for value in data:
                    if isinstance(value,(list,dict)):
                        walk(value)
        walk(json.loads(raw))
        payloads[sha] = name if found else None
        if found:
            keys.update(found)
            files[name] = dict(sha256=sha,records=len(found),unique=len(set(found)),
                               index_sha256=sha256(("\n".join(sorted(set(found)))+"\n").encode()).hexdigest())

    def zip_docs(label,z):
        for item in z.infolist():
            path = label+"!"+item.filename
            if item.filename.lower().endswith(".json"):
                scan(path,z.read(item))
            elif item.filename.lower().endswith(".zip"):
                with zipfile.ZipFile(BytesIO(z.read(item))) as nested:
                    zip_docs(path,nested)

    roots = [DIPLOM/"RL_exps_prev/results",DIPLOM/"results"]
    for root in roots:
        # Поиск только путей к JSON с массивом геометрии, закрытая V00 представлена её индексом.
        globs = ["-g","*.json","-g","!**/.venv/**","-g","!**/E-0020/split/**","-g","!**/E-0020/evaluation/**",
                 "-g","!**/E-0020/train-t01/**"]
        res = subprocess.run(["rg","-l","-U","--text",marker.pattern.decode(),str(root),*globs],capture_output=True,encoding="utf-8")
        assert res.returncode in (0,1)
        for fn in res.stdout.splitlines():
            p=Path(fn)
            scan(p.relative_to(DIPLOM).as_posix(),p.read_bytes())
    for path in sorted(roots[0].rglob("*.zip")):
        if ".venv" in path.parts:
            continue
        with zipfile.ZipFile(path) as z:
            zip_docs(path.relative_to(DIPLOM).as_posix(),z)
    return files,keys


def main():
    reg,t00,v,v00,parent,auditor,_ = inputs()
    proof = json.loads((parent.SPLIT/v["audit"]).read_bytes())
    base = set.union(*parent.load_references(v00,auditor,v,proof).values())
    archive = json.loads((PRIVATE/"archive-registry.json").read_bytes())
    missing = set((PRIVATE/"archive-unmapped.txt").read_text("ascii").split())
    assert digest(PRIVATE/"archive-unmapped.txt")==archive["unresolved_index_sha256"]
    root = DIPLOM/"RL_exps_prev/results"
    twin = root/"RL90-2steps/survey/twin-geometries-2400.txt"
    rules = [root/"RL90-2steps/survey/twin_trees.cpp",root/"RL90-2steps/twin_geometry_inventory.py",
             root/"RL90-2steps/survey/twin_observations.py",root/"RL90-2steps/survey/twin-geometry-audit-2400.json"]
    twin_receipt = json.loads(rules[-1].read_bytes())
    twin_keys = set(twin.read_text("ascii").split())
    assert digest(twin)==twin_receipt["sha256"] and len(twin_keys)==twin_receipt["unique"]==18576
    # pure() требует внешних стен и открытых нечётных центров. Обмен меняет только внутренние рёбра.
    unaccounted = missing - twin_keys - base
    # Для старого архива каталога сопоставляем D4 без обрезки с текущим отпечатком.
    catalog, catalog_hashes = set(), {}
    for path in sorted((DIPLOM/"maze/levels").glob("*.txt")):
        rows = [s.translate(str.maketrans("ABFR","....")) for s in path.read_text("utf-8-sig").splitlines()[2:]]
        options=[]
        for _ in range(4):
            options.extend(("\n".join(rows),"\n".join(reversed(rows))))
            rows=["".join(s) for s in zip(*rows[::-1])]
        key=sha256(min(options).encode()).hexdigest()
        if key in unaccounted:
            catalog.add(key)
            catalog_hashes[path.name] = digest(path)
            assert auditor.shape(rows) in base
    # В этих реестрах поля splits/geometry содержат контрольные суммы целых файлов или списков.
    meta = set()
    seq = root/"E-0016/sequence"
    for slot,entry in json.loads((seq/"bank.json").read_bytes())["splits"].items():
        assert entry["sha256"]==digest(seq/(slot+".jsonl"))
        meta.add(entry["sha256"])
    hard = root/"RL90-2steps/curriculum/hard-terminal"
    for slot,entry in json.loads((hard/"banks.json").read_bytes())["panels"].items():
        for label,record in archive["source_files"].items():
            if record["sha256"]==entry["sha256"]:
                if "!" in label:
                    loc,member=label.split("!",1)
                    with zipfile.ZipFile(DIPLOM/loc) as z:
                        raw=z.read(member)
                else:
                    raw=(DIPLOM/label).read_bytes()
                old_keys=sorted({json.loads(s)["geometry"] for s in raw.splitlines()})
                assert sha256("\n".join(old_keys).encode()).hexdigest()==entry["geometry"]
                break
        else:
            raise ValueError(f"Отсутствует банк {slot}")
        meta.add(entry["geometry"])
    last=root/"RL90-2steps/witness-exit/last-frontier"
    seq_hash=json.loads((last/"banks.json").read_bytes())["geometry"]
    assert digest(last/"geometry.txt")==seq_hash
    meta.add(seq_hash)
    assert not (unaccounted-catalog-meta), "Нет подтверждённого соответствия отпечатков"
    files,additional=extra_grids(auditor)
    index = (PRIVATE/"archive-fingerprints.txt").read_text("ascii").split()
    assert digest(PRIVATE/"archive-fingerprints.txt")==archive["archived_index_sha256"]
    combined=(set(index)-meta-catalog)|additional
    out = PRIVATE/"checked-archive-fingerprints.txt"
    v00.write(out,("\n".join(sorted(combined))+"\n").encode())
    report=dict(archive_registry_sha256=digest(PRIVATE/"archive-registry.json"),
                verified_sources=archive["sources"],additional_json_documents=files,
                unique_additional_grid_fingerprints=len(additional),known_gridless=len(missing&base),
                twin_fingerprints=len(twin_keys),twin_fingerprints_sha256=digest(twin),
                twin_proof="Штатный Tree::pure требует наружных стен и дорог во всех нечётных центрах. "
                           "twin_exchanges меняет только внутренние рёбра смешанной чётности. "
                           "Точный внешний контур поэтому уже равен одной стене, как в E-0018 shape.",
                source_sha256={p.relative_to(DIPLOM).as_posix():digest(p) for p in rules},
                legacy_catalog_remapped=catalog_hashes,confirmed_aggregate_sha256_count=len(meta),
                unclassified_geometry_fingerprints=0,combined_fingerprints=len(combined),
                checked_archive_sha256=digest(out))
    v00.write(PRIVATE/"archive-compatibility.json",v00.json_bytes(report))
    print("Архив совместим",len(combined),"без классификации",0,"JSON с геометрией",len(files),flush=True)


if __name__=="__main__":
    main()
