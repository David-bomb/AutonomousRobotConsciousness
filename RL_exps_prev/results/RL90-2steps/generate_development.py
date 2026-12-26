"""Generate and audit four prospectively registered development hundreds from the original generator."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from prepare_wave3 import HERE, ROOT, encode, put

FOLDERS={6:"development-new",7:"development-seven",11:"development-eleven",12:"development-twelve",
         13:"development-thirteen",14:"development-fourteen",15:"rotor-return-hold",16:"passage-hold",
         17:"initial-scenario-hold",18:"lattice-hold",24:"decision-tree-hold"}
PLANS={15:"rotor-return-plan.json",16:"passage-plan.json",17:"initial-scenario-plan.json",
       18:"lattice-plan.json",24:"decision-tree-plan.json",26:"early-physical-plan.json"}
FOLDERS[26]="early-physical-hold"
FOLDERS[28]="automaton-tutor-hold"
FOLDERS[30]="resource-sensitivity-hold"
PLANS[28]="automaton-tutor-plan.json"
PLANS[30]="resource-sensitivity-plan.json"
FOLDERS[32]="transfer-banks-32"
PLANS[32]="witness-transfer-plan.json"
FOLDERS[34]="recovery-hold"
PLANS[34]="recovery-plan.json"
FOLDERS[36]="transfer-banks-36"
PLANS[36]="nearest-replication-plan.json"
FOLDERS[37]="twin-student-hold"
PLANS[37]="twin-student-plan.json"
FOLDERS[39]="second-leg-hold"
PLANS[39]="second-leg-plan.json"
FOLDERS[41]="landmark-router-hold"
PLANS[41]="landmark-router-plan.json"
FOLDERS[43]="fuel-gradient-hold"
PLANS[43]="fuel-gradient-plan.json"
FOLDERS[45]="walk-grammar-hold"
PLANS[45]="walk-grammar-plan.json"
FOLDERS[47]="budget-risk-hold"
PLANS[47]="budget-risk-plan.json"
FOLDERS[49]="exit-distribution-hold"
PLANS[49]="exit-distribution-plan.json"
FOLDERS[51]="first-refuel-hold"
PLANS[51]="first-refuel-plan.json"
FOLDERS[53]="transfer-banks-53"
PLANS[53]="contact-transfer-plan.json"
FOLDERS[54]="origin-policy-hold"
PLANS[54]="origin-policy-plan.json"
FOLDERS[55]="mixed-budget-hold"
PLANS[55]="mixed-budget-plan.json"
FOLDERS[57]="capacity-policy-hold"
PLANS[57]="capacity-policy-plan.json"
FOLDERS[59]="capacity-causal-hold"
PLANS[59]="capacity-causal-plan.json"
FOLDERS[61]="observable-lookahead-hold"
PLANS[61]="observable-lookahead-plan.json"
FOLDERS[63]="early-probe-hold"
PLANS[63]="early-probe-plan.json"
FOLDERS[65]="density-worlds-hold"
PLANS[65]="density-physics-menu.json"
FOLDERS[67]="sequential-returns-hold"
PLANS[67]="sequential-physics-menu.json"
FOLDERS[70]="transfer-banks-70"
PLANS[70]="belief-rollout-transfer-plan.json"
FOLDERS[79]="pocket-policy-hold"
PLANS[79]="pocket-policy-plan.json"
FOLDERS[81]="early-pocket-hold"
PLANS[81]="early-pocket-plan.json"
FOLDERS[83]="fuel-repair-bridge-hold"
PLANS[83]="fuel-repair-bridge-plan.json"
FOLDERS[85]="necessary-order-hold"
PLANS[85]="necessary-order-plan.json"
FOLDERS[87]="composition-hold"
PLANS[87]="composition-plan.json"
FOLDERS[88]="transfer-banks-88"
PLANS[88]="composition-transfer-plan.json"
FOLDERS[89]="credit-return-hold"
PLANS[89]="credit-return-plan.json"
FOLDERS[90]="transfer-banks-90"
PLANS[90]="credit-return-transfer-plan.json"
FOLDERS[91]="exit-frontier-hold"
PLANS[91]="exit-frontier-plan.json"
FOLDERS[93]="combined-credit-hold"
PLANS[93]="combined-credit-plan.json"


def main(wave=6):
    sys.path.insert(0,str(ROOT))
    generator=import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    config=json.loads((HERE/"fresh-development.json").read_bytes())
    forbidden=set()
    sources=["results/E-0016/data/train.jsonl","results/E-0016/data/dev.jsonl",
             "results/E-0016/sequence/train.jsonl","results/E-0016/sequence/spatial/large.jsonl",
             "results/ARC-dot/source/ARC-stress-100/maps.jsonl","results/E-0007/fresh.jsonl","results/E-0009/fresh.jsonl"]
    for name in sources:
        with (ROOT/name).open(encoding="utf8") as f:
            forbidden.update(json.loads(s)["geometry"] for s in f)
    seeds=config["seeds"]
    if wave!=6:
        prior=[folder for number,folder in FOLDERS.items() if number<wave]
        for bank in prior:
            for source in sorted((HERE/bank).glob("block-*.jsonl")):
                forbidden.update(json.loads(s)["geometry"] for s in source.read_bytes().splitlines())
                sources.append(source.relative_to(HERE).as_posix())
        plan=PLANS.get(wave,f"wave{wave}-plan.json")
        seeds=json.loads((HERE/plan).read_bytes())["seeds"]
    if wave>=14:
        origin=HERE.parent/"diplom-rl90-origin"
        if not origin.is_dir():origin=HERE/"origin"
        names=[origin/"inverse-history"/(s+"-train.jsonl") for s in ("first","second")]
        names.extend(origin/"arrival-arbitration"/(s+".jsonl") for s in ("hold-1","hold-2"))
        for item in names:
            forbidden.update(json.loads(line)["geometry"] for line in item.read_bytes().splitlines())
            sources.append("diplom-rl90-origin/"+item.relative_to(origin).as_posix())
    if wave>=32:
        for category,task in (("resource","budget-returns"),("witness","specific-stations"),("late","terminal-options"),("contact","contact-values"),("directions","family-fuel")):
            branch=HERE.parent/("diplom-rl90-"+category)
            if not branch.is_dir():branch=HERE/category
            for path in sorted((branch/task).glob("*.jsonl")):
                if not any(s in path.name for s in ("maps","hold-","pick","calib")):continue
                rows=[json.loads(s) for s in path.read_bytes().splitlines()]
                if rows and all("grid" in r and "geometry" in r for r in rows):
                    forbidden.update(r["geometry"] for r in rows)
                    sources.append(category+"/"+task+"/"+path.name)
    if wave>=37:
        inventory=HERE/"survey/twin-geometries-2400.txt"
        forbidden.update(inventory.read_text(encoding="ascii").splitlines())
        sources.append("survey/twin-geometries-2400.txt")
    if wave>=49:
        from bank_exclusions import extra
        additional,references=extra()
        forbidden.update(additional)
        sources.extend(s for s in references if s not in sources)
    folder=HERE/FOLDERS[wave]
    folder.mkdir(exist_ok=True);manifest={}
    for i,seed in enumerate(seeds,1):
        generator.SEED=seed;fname=folder/f"block-{i}.jsonl"
        if fname.exists():
            rows=[json.loads(s) for s in fname.read_bytes().splitlines()]
        else:
            rows=[]
            for item in generator.generate(excluded=forbidden):
                item["name"]=f"fresh-{seed}-{item['name']}";rows.append(item)
            put(fname,b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows))
        keys={r["geometry"] for r in rows}
        assert len(rows)==len(keys)==100 and not keys.intersection(forbidden)
        assert Counter(r["tier"] for r in rows)=={f"H{k}":25 for k in range(1,5)}
        assert all(generator.geometry(r["grid"])==r["geometry"] for r in rows)
        forbidden.update(keys);manifest[fname.name]=dict(seed=seed,count=100,sha256=sha256(fname.read_bytes()).hexdigest())
        print(fname.name,manifest[fname.name],flush=True)
    put(folder/"manifest.json",encode(dict(generator_sha256=sha256((ROOT/config["generator"]).read_bytes()).hexdigest(),
        comparison_sources=sources,banks=manifest)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wave",type=int,choices=FOLDERS,default=6)
    main(parser.parse_args().wave)
