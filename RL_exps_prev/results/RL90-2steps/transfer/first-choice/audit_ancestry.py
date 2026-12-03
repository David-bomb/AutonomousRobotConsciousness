"""Связать происхождение реально вызываемых весов с независимыми учебными геометриями."""
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path


HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),
         Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
SOURCE=DIP/"results/E-0016"
RUN=DIP/"results/RL90-2steps"


def obj(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    roots=[HERE/"hold-initial-bank.json",HERE/"hold-bank.json"]
    banks=[{row["geometry"] for row in obj(path)["maps"]} for path in roots]
    audited=obj(HERE/"hold-ancestry.json")
    assert len(banks[0]&banks[1])==audited["initial_retained"]==59
    for label,group in zip(("initial_sha256","final_sha256"),banks):
        assert sha256("\n".join(sorted(group)).encode()).hexdigest()==audited[label] and len(group)==100
    paths=[SOURCE/q for q in ("sequence/bank.py","sequence/bank.json","sequence/train.py","sequence/sensor.py",
            "sequence/runs/mission600/config.json","sequence/prepare-train-600.json","sequence/prepare-partial-100.json",
            "prev-two/fit.py","prev-two/terminal.py","prev-two/registration.json","prev-two/weights/wave1.json",
            "prev-two/weights/super1500.json","prev-two/conservative/registration.json","prev-two/cautious_fit.py",
            "runs/pilot200/config.json","runs/recovery800/config.json","frozen.json","pilot.py")]
    paths.extend(RUN/q for q in ("survey/path-head.json","survey/fit_head.py","survey/path_model.py","survey/fit_paths.py",
                "survey/fit_spatial.py","survey/policy.py","fuelreturn/runtime.py","fuelreturn/fuel_policy.py",
                "fuelreturn/weights.json","departure/release_phase.py","wave4/seal.json"))
    seq=obj(SOURCE/"sequence/bank.json")["splits"]
    assert digest(SOURCE/"sequence/train.jsonl")==seq["train"]["sha256"]
    parent=obj(SOURCE/"sequence/runs/mission600/config.json")
    assert parent["init"]==obj(SOURCE/"frozen.json")["weights_sha256"]
    assert parent["maps"]==600 and parent["partial_maps"]==100
    init=obj(SOURCE/"runs/recovery800/config.json")
    assert init["maps"]==800 and obj(SOURCE/"runs/pilot200/config.json")["maps"]==200
    assert init["bank"]["train"]["sha256"]==digest(SOURCE/"data/train.jsonl")
    assert obj(SOURCE/"prev-two/weights/wave1.json")["training"]["parent"]=="super1500"
    assert obj(SOURCE/"prev-two/weights/super1500.json")["training"]["groups"]==["clean","deviate"]
    assert obj(RUN/"survey/path-head.json")["maps"]==716
    config=obj(RUN/"fuelreturn/weights.json")["weights"]["chain"]
    assert [c.get("service",c.get("support",c.get("proof"))) for c in config]==[2,11,"bound"]
    rows=tuple(map(json.loads,(SOURCE/"data/train.jsonl").read_bytes().splitlines()))
    sources={}
    for label,items in (("fuelreturn/weights.json fit",rows[200:400]),("fuelreturn/weights.json selection",rows[500:600]),
                 ("recovery800/rl.pt and mission600 wall prior",rows),("pilot200/rl.pt",rows[:200])):
        ids={r["geometry"] for r in items}
        sources[label]={"size":len(ids),"initial_intersection":len(ids&banks[0]),"final_intersection":len(ids&banks[1])}
    assert all(v["final_intersection"]==0 for v in sources.values())
    ancestry={
        "geometric_ancestry":audited["sources"],"supplemental_direct_intersections":sources,
        "initial_geometries_sha256":audited["initial_sha256"],"final_geometries_sha256":audited["final_sha256"],
        "initial_and_final_manifest_sha256":{p.name:digest(p) for p in roots},
        "sources_sha256":{p.relative_to(DIP).as_posix():digest(p) for p in paths},
        "component_notes":{
          "survey/path-head.pt":"716 map names reconstructed from saved head-data filenames; parent fitting metadata confirms 716 distinct maps and the deployed weights hash. No independently signed per-sample file list was available in the original seal.",
          "survey/paths.bin and spatial.pt":"Path dictionary uses data/train[200:800]. Image predictor uses large[:8000] for training and large[8000:8400] for model selection.",
          "wave3-conservative/model.pt":"The live feature path uses the early head and cautious correction. The late joint head of the package does not choose any action on the active route. Conservative source covers all eight registered batches, including two assessment batches as a superset.",
          "wave1/early":"wave1 contains super1500 trained on clean and deviate. Tested against all registered terminal and probe maps as supersets. Extra group was used only by a different phase and is not an ancestor of this checkpoint.",
          "mission600":"Supervised training and terminal reinforcement learning use the 600-map manifest; 100 partial examples augment supervision. The sensor initialization trains on those same sets. Its earlier recovery800 initialization and pilot200 ancestor use the checked data/train superset.",
          "departure":"train-phase-weights.json supplies the late scores. The reserve weights are a checked superset. A frozen support=11 uses a native witness and phase fields, without the learned gate or the alternative v2 scorer.",
          "fuelreturn":"Candidate weights selection uses data/train[500:600], fitting bank [200:400]. Active branches are service=2, support=11 and proof=bound; learned gate weights are present in the seal and dormant.",
          "prior_checkpoint_validation":"Upstream models used shared dev and a separate sequence probe. The registered bank generator asserts geometry exclusion of dev before sequence/train and uniqueness against probe; canonical train digest verified from its manifest. Source-of-generation evidence only. No historical or old confirmation routes were opened for this audit.",
          "scope":"Independence is a geometry comparison for documented/archived corpora. Unrecorded exploratory runs, undocumented human choice of architectures, and per-sample ancestry outside retained manifests cannot be ruled out."}}
    target=HERE/"ancestry-evidence.json"
    raw=(json.dumps(ancestry,indent=2,ensure_ascii=False)+"\n").encode()
    if target.exists():
        assert target.read_bytes()==raw
    else:
        target.write_bytes(raw)
    print("verified",len(audited["sources"]),len(sources),audited["final_sha256"])


if __name__=="__main__":
    main()
