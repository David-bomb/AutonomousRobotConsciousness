"""Resume after the verified first terminal, without any second Environment for that row."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import sys

from prepare_t02 import HERE, PRIVATE, ROOT, REG_SHA, inputs, read, save, sha

PASS="470b40729ff4a2df8973812f5502c96ad00ccbfedaa795b217c46ad0c6449b2b"
FIRST_NAME_SHA="bd2dd5eb60f76af970dedba752b842e9174f912846b695e137b61555f23ee4f4"


def main():
    reg,_,t00,_,v00,*_=inputs()
    card=(ROOT/"docs/experiments/E-0020-blind-validation.md").read_text("utf-8-sig")
    assert "T02-witness-r1" in card and sha(HERE/"admission-check.json")==PASS
    gate=read(HERE/"geometry-audit.json")
    admission=read(HERE/"admission-check.json")
    assert admission["gate_sha256"]==sha(HERE/"geometry-audit.json")
    assert admission["maps"]==admission["independent_matches"]==reg["maps"]==12000
    assert not any(admission["overlaps"].values()) and all(sha(HERE/k)==h for k,h in gate["source_sha256"].items())
    assert read(PRIVATE/"witness-started.json")["admission_sha256"]==PASS
    original=PRIVATE/"witnesses.jsonl"
    assert original.read_bytes()==b""
    v00.write(PRIVATE/"witness-original-empty.jsonl",b"")
    source=PRIVATE/"candidate.jsonl"
    route_path=PRIVATE/"routes.jsonl"
    save(PRIVATE/"r1-started.json",dict(run="T02-witness-r1",new_native_rows=[2,12000],
         recover_row=1,admission_sha256=PASS,procedure_sha256=sha(HERE/"continue_witness.py"),
         recovery_registration_sha256=sha(HERE/"protocol-witness-r1.md"),original_error_sha256=sha(PRIVATE/"witness-failed.txt"),
         utc=datetime.now(timezone.utc).isoformat()))
    steps=0
    statuses=Counter()
    with source.open("rb") as cases,route_path.open("rb") as certs,original.open("ab") as log:
        for i,(m,c) in enumerate(zip(cases,certs,strict=True),1):
            row,cert=json.loads(m),json.loads(c)
            name=cert.pop("name")
            assert row["name"]==name and name.startswith("e20-t02-train-")
            cert["path"]=list(map(tuple,cert["path"]))
            if i==1:
                assert sha256(name.encode()).hexdigest()==FIRST_NAME_SHA and len(cert["path"])-1==29
                record=dict(name=name,status="SUCCESS",steps=29,provenance="original native postcondition at prepare_v00.py:122")
                save(PRIVATE/"first-row-recovery.json",dict(**record,physical_repeats=0,
                     first_case_line_sha256=sha256(m).hexdigest(),first_route_line_sha256=sha256(c).hexdigest(),
                     native_procedure_sha256=sha(ROOT/"results/E-0020/split/prepare_v00.py"),
                     original_error_sha256=sha(PRIVATE/"witness-failed.txt")))
            else:
                result,=v00.replay([row],{name:cert})
                record=dict(name=name,status=result["status"],steps=result["steps"])
            assert record["status"]=="SUCCESS" and record["steps"]==len(cert["path"])-1>0
            log.write(v00.jsonl_bytes([record]))
            log.flush()
            steps+=record["steps"]
            statuses[record["status"]]+=1
    assert statuses=={"SUCCESS":12000} and sha(source)==admission["train_sha256"]
    dest=HERE/"train.jsonl"
    assert not dest.exists()
    source.rename(dest)
    paths=[dest,*[HERE/f for f in ("train-fingerprints.txt","geometry-audit.json","registration.json","bank-registry.json",
          "prepare_t02.py","verify_t02.py","admission-check.json","continue_witness.py","protocol-witness-r1.md")],
          *[PRIVATE/f for f in ("routes.jsonl","rejections.jsonl","witnesses.jsonl","witness-started.json","witness-failed.txt",
                                "witness-original-empty.jsonl","first-row-recovery.json","r1-started.json")]]
    manifest=dict(run="D-T02",seed=reg["seed"],split="train",train=dest.name,sha256=sha(dest),maps=12000,families=reg["families"],
        fingerprints_sha256=sha(HERE/"train-fingerprints.txt"),registration_sha256=REG_SHA,
        geometry_audit_sha256=admission["gate_sha256"],admission_sha256=PASS,geometry_overlap=0,internal_duplicates=0,
        rejected_collisions=gate["retries"].get("D4 collision",0),witness_success=12000,witness_steps=steps,
        witness_runs={"T02-witness":1,"T02-witness-r1":11999},replayed_twice=0,previous_bank_rollouts=0,policy_rollouts=0,
        python=sys.version,source_hashes=t00["sources_sha256"],reference_pins=reg["reference_files_sha256"],
        artifacts_sha256={p.relative_to(HERE).as_posix():sha(p) for p in paths},utc=datetime.now(timezone.utc).isoformat())
    save(HERE/"manifest.json",manifest)
    print("Physical success",dict(statuses),"steps",steps)


if __name__=="__main__":
    main()
