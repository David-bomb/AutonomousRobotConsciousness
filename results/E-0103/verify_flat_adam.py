"""Для каждой пары бюджет хранится у родителя, а веса у дочерних ветвей."""
from pathlib import Path
import json
from review_revision import check_inventory
from unittest.mock import patch
from protocol import HERE,course,digest,read
import verify_service_course_cut as coverage


def main():
    phase=HERE/"flat-adam"
    out=HERE/"through-flat-adam"
    result=read(phase/"complete.json")
    spec=read(phase/"registration.json")
    assert result["registration"]==digest(phase/"registration.json")
    pairs=result["comparisons"]
    assert [[w["g"],w["method"]]for w in pairs[:8]]==spec["cells"]
    assert len(pairs)==11 and all(p["skip"]["dev"]<=34 for p in pairs)
    assert pairs[-1]["cold"] and pairs[-1]["method"]=="sapo" and pairs[-1]["g"]==32
    folders=[]
    for p in pairs:
        assert p["delta"]==p["skip"]["dev"]-p["default"]["dev"]
        for arm in ("default","skip"):
            source="scratch" if p["cold"] else "family34-matched"
            if arm=="skip":source+="-flat-skip"
            key=f"runs/{p['method']}-g{p['g']}-{source}-s{p['seed']}-leader-native-frontier/{p['budget']}"
            f=HERE/key
            s=read(f/"summary.json")
            assert p["budget"]==s["config"]["budget"] and p["seed"]==s["config"]["seed"]
            assert s["weights"]==digest(f/"weights.pt")
            assert all(s[k]==v for k,v in p[arm].items() if k!="omitted")
            if arm=="skip":
                assert read(f/"flat-step-counts.json")==dict(actual=s["updates"],omitted=p[arm]["omitted"],weights=s["weights"])
            folders.append(key)
    assert len(set(folders))==22
    def capture():
        rows={}
        with (HERE/"events.jsonl").open(encoding="utf-8")as f:
            for line in f:
                e=json.loads(line)
                if e["event"]!="measured":continue
                k=e["folder"]
                assert k.startswith("runs/") and k not in rows
                p=HERE/k/"summary.json"
                assert read(p)["weights"]==e["weights"]
                rows[k]=digest(p)
                if k==folders[-1]:break
        assert set(folders)<=rows.keys()
        prev=read(HERE/"through-midway-training/inventory.json")["folders"]
        assert prev.items()<=rows.items() and set(rows)-set(prev)==set(folders)-set(prev)
        check_inventory(out/"inventory.json",dict(code=digest(Path(__file__)),verifier=digest(HERE/"verify_series.py"),
                   study=phase.name,complete=digest(phase/"complete.json"),cutoff=folders[-1],weights=pairs[-1]["skip"]["weights"],folders=rows))
    with patch.object(coverage,"OUT",out),patch.object(coverage,"TAG",out.name+"-frozen"),patch.object(coverage,"capture",capture):
        coverage.main()


if __name__=="__main__":main()
