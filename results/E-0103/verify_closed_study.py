"""Зафиксировать границу завершённой серии по последнему замороженному онлайн-снимку."""
import argparse
import json
from review_revision import check_inventory
from pathlib import Path
from unittest.mock import patch
from protocol import HERE,course,digest,read
import verify_service_course_cut as coverage


def verify(study,folder):
    complete=HERE/study/"complete.json"
    closing=HERE/folder/"summary.json"
    assert complete.is_file() and closing.resolve().is_relative_to((HERE/"runs").resolve())
    weights=read(closing)["weights"]
    def contains_snapshot(node):
        if isinstance(node,list): return any(contains_snapshot(v) for v in node)
        if isinstance(node,dict):
            return (node.get("weights")==weights and node.get("budget")==int(closing.parent.name)) or any(contains_snapshot(v) for v in node.values())
        return False
    assert contains_snapshot(read(complete))
    out=HERE/("through-"+study)
    def capture():
        folders={}
        with (HERE/"events.jsonl").open(encoding="utf-8") as file:
            for line in file:
                e=json.loads(line)
                if e["event"]!="measured": continue
                k=e["folder"]
                p=HERE/k/"summary.json"
                assert k.startswith("runs/") and read(p)["weights"]==e["weights"]
                folders[k]=digest(p)
                if k==folder:
                    assert e["weights"]==weights
                    break
            else: raise ValueError("Closing snapshot missing from native measurements")
        check_inventory(out/"inventory.json",dict(code=digest(Path(__file__)),verifier=digest(HERE/"verify_series.py"),
                        study=study,complete=digest(complete),cutoff=folder,weights=weights,folders=folders))
    with patch.object(coverage,"OUT",out),patch.object(coverage,"TAG",out.name+"-frozen"),patch.object(coverage,"capture",capture):
        coverage.main()


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("study")
    args.add_argument("folder")
    v=args.parse_args()
    verify(v.study,v.folder)
