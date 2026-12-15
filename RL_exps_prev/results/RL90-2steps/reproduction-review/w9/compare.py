"""Unblind only after the new official summary and development selection have been written."""
from hashlib import sha256
import argparse
import gzip
import json
from pathlib import Path
import zipfile
from itertools import zip_longest

from backup import DIP, RL, MANIFEST, HERE as BASE
from context import RUN as HERE
from stage import LOCAL, sha, write


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def read(path):
    return json.loads(path.read_bytes())


def score_difference(new,old):
    def steps(f):
        next(f)
        for line in f:
            data=json.loads(line)
            if isinstance(data,list):
                yield data
    same_view=changed_scores=changed_actions=changed_transition=0
    first_score=first_action=None
    previous_new=previous_old=None
    with gzip.open(new,"rb") as nf,gzip.open(old,"rb") as of:
        for step,(a,b) in enumerate(zip_longest(steps(nf),steps(of)),1):
            if a is None or b is None:
                continue
            if a[:9]==b[:9] and previous_new==previous_old:
                same_view+=1
                if a[9]!=b[9]:
                    changed_scores+=1
                    if first_score is None:
                        first_score=dict(step=step,new_scores=a[9],old_scores=b[9])
            if a[10]!=b[10]:
                changed_actions+=1
                if first_action is None:
                    first_action=dict(step=step,new_action=a[10],old_action=b[10])
            if a[11:]!=b[11:]:
                changed_transition+=1
            # The public last move/moved and previous actual F/R readings are also decision inputs.
            previous_new=a[10],a[11],a[5],a[6]
            previous_old=b[10],b[11],b[5],b[6]
    return dict(same_observation_steps=same_view,changed_scores_at_same_observation=changed_scores,
                changed_actions_at_same_step=changed_actions,changed_transitions_at_same_step=changed_transition,
                first_score_difference=first_score,first_action_difference=first_action)


def compare_selection(fresh):
    report = {}
    for family in ("wave4","first","combined"):
        for label in ("dev","1","2","3","4"):
            new = rows(fresh/family/(label+".jsonl"))
            if family=="wave4" and label=="dev":
                old = [r for r in read(RL/"wave4-control/episodes.json") if r["split"]=="dev"]
                values = [(r["id"],r["geometry"],r["final"]["outcome"],r["final"]["steps"],
                           r["final"]["refuels"],r["final"]["repairs"],r["actions_sha256"]) for r in old]
            else:
                path=(RL/"fresh-seven-runs/wave4-0"/("block-"+label+".jsonl") if family=="wave4"
                      else RL/"first-central"/family/(label+".jsonl"))
                old = rows(path)
                values = [(r["id"],r["geometry"],r["outcome"],r["steps"],
                           r.get("refuels",r.get("fuel_stops")),r["repairs"],sha256(bytes.fromhex(r["actions"])).hexdigest()) for r in old]
            current=[(r["id"],r["geometry"],r["outcome"],r["steps"],r["refuels"],r["repairs"],
                      sha256(bytes.fromhex(r["actions"])).hexdigest()) for r in new]
            mismatches = [dict(index=i,new=n,old=o) for i,(n,o) in enumerate(zip(current,values)) if n!=o]
            report[family+"/"+label] = dict(count=len(current),expected=len(values),success=sum(r["outcome"]=="SUCCESS" for r in new),
                       steps=sum(r["steps"] for r in new),differing=mismatches,exact=current==values)
    return report


def training_changes():
    from io import BytesIO
    import numpy as np
    import torch
    source=RL/"transfer/first-choice"
    target=HERE/"trained/first"
    old_net=torch.load(source/"frozen.pt",map_location="cpu",weights_only=True)
    new_net=torch.load(target/"frozen.pt",map_location="cpu",weights_only=True)
    differences={}
    for name,old in old_net["state"].items():
        new=new_net["state"][name]
        differences[name]=dict(elements=old.numel(),different=int((old!=new).sum()),max_abs=float((old-new).abs().max()))
    map_changes=[]
    old_states=new_states=0
    with zipfile.ZipFile(source/"training-samples.zip") as archive:
        old_files=set(archive.namelist())
        new_files={f.name for f in (target/"samples").glob("*.npz")}
        for name in sorted(new_files|old_files):
            old_np=np.load(BytesIO(archive.read(name))) if name in old_files else None
            new_np=np.load(target/"samples"/name) if name in new_files else None
            try:
                n1=len(old_np["x"]) if old_np is not None else 0
                n2=len(new_np["x"]) if new_np is not None else 0
                old_states+=n1
                new_states+=n2
                keys=[k for k in ("x","m","y","o","a") if old_np is None or new_np is None or
                      not np.array_equal(old_np[k],new_np[k])]
                if keys:
                    map_changes.append(dict(name=name,old=n1,new=n2,different_arrays=keys))
            finally:
                if old_np is not None: old_np.close()
                if new_np is not None: new_np.close()
    return dict(old_states=old_states,new_states=new_states,changed_feature_maps=map_changes,
                old_config=old_net["config"],new_config=new_net["config"],tensors=differences)


def main(named_first=False):
    fresh, control = HERE/"new-selection",HERE/("new-control-first" if named_first else "new-control")
    new_summary = read(control/"summary.json")
    original = read(MANIFEST)["files"]
    changed_originals = [name for name,v in original.items() if sha(DIP/name)!=v["sha256"]]
    new_episodes={(r["split"],r["id"]):r for r in read(control/"episodes.json")}
    old_episodes={(r["split"],r["id"]):r for r in read(RL/"wave9-control/episodes.json")}
    official={}
    tape_rows=[]
    for split in ("dev","I","II","III"):
        sources = sorted((control/split).glob("*.jsonl.gz"))
        previous={p.name:p for p in (RL/"wave9-control"/split).glob("*.jsonl.gz")}
        names = {p.name for p in sources}
        if len(sources)!=100 or names!=set(previous):
            raise ValueError(split)
        different_raw=[]
        different_content=[]
        changed_routes=[]
        rescued=[]
        lost=[]
        for src in sources:
            old=previous[src.name]
            key=(split,src.name.removesuffix(".jsonl.gz"))
            nrow,orow=new_episodes[key],old_episodes[key]
            if nrow["geometry"]!=orow["geometry"]:
                raise ValueError(key)
            if nrow["actions_sha256"]!=orow["actions_sha256"]:
                changed_routes.append(nrow["id"])
            nwin=nrow["final"]["outcome"]=="SUCCESS"
            owin=orow["final"]["outcome"]=="SUCCESS"
            if nwin and not owin:
                rescued.append(nrow["id"])
            if owin and not nwin:
                lost.append(nrow["id"])
            tape=dict(split=split,id=nrow["id"],geometry=nrow["geometry"],
                      new_terminal=nrow["final"],old_terminal=orow["final"],
                      new_actions_sha256=nrow["actions_sha256"],old_actions_sha256=orow["actions_sha256"],
                      new_gzip_sha256=sha(src),old_gzip_sha256=sha(old))
            if tape["new_gzip_sha256"]!=tape["old_gzip_sha256"]:
                different_raw.append(src.name)
                with gzip.open(src,"rb") as n, gzip.open(old,"rb") as o:
                    if n.read()!=o.read():
                        different_content.append(src.name)
                tape.update(score_difference(src,old))
            else:
                tape.update(same_observation_steps=nrow["final"]["steps"],changed_scores_at_same_observation=0,
                            changed_actions_at_same_step=0,changed_transitions_at_same_step=0,
                            first_score_difference=None,first_action_difference=None)
            tape_rows.append(tape)
        official[split]=dict(count=len(sources),differing_gzip=different_raw,differing_trace=different_content,
                             changed_actions=changed_routes,rescued=rescued,lost=lost,
                             **new_summary["banks"][split])
    assets = {}
    for left,right in [(HERE/"trained/first"/n,RL/"transfer/first-choice"/n) for n in
            ("first-head.pt","frozen.pt","fit-report.json","freeze.json","seal.json")]+[
            (BASE/"trained/joint/maps.bin",RL/"transfer/topology/primary/maps.bin"),
            (fresh/"wave9-candidates.json",RL/"wave9-candidates.json"),
            (fresh/"wave9-decision.json",RL/"wave9-decision.json"),
            (LOCAL/"wave9"/("named-first-selection.json" if named_first else "selection.json"),RL/"wave9/selection.json"),
            (LOCAL/"wave9"/("named-first-seal.json" if named_first else "seal.json"),RL/"wave9/seal.json"),
            (control/"episodes.json",RL/"wave9-control/episodes.json"),
            (control/"summary.json",RL/"wave9-control/summary.json")]:
        a,b=sha(left),sha(right)
        assets[str(left.relative_to(BASE)).replace("\\","/")]=dict(new=a,old=b,exact=a==b)
    selection = compare_selection(fresh)
    training=training_changes() if (HERE/"parent-registration.json").is_file() else None
    pick = sorted((HERE/"trained/first/pick").glob("*.json"))
    with zipfile.ZipFile(RL/"transfer/first-choice/physical-episodes.zip") as archived:
        pick_names = {k for k in archived.namelist() if k.startswith("pick/")}
        if {"pick/"+f.name for f in pick}!=pick_names or len(pick)!=100:
            raise ValueError("Training pick coverage")
        different_pick = [f.name for f in pick if f.read_bytes()!=archived.read("pick/"+f.name)]
    exact=(all(v["exact"] for v in assets.values()) and all(v["exact"] for v in selection.values())
           and all(not v["differing_trace"] for v in official.values()) and not different_pick and not changed_originals)
    parent_file=HERE/"parent-registration.json"
    selected_spec=LOCAL/"wave9"/("named-first-seal.json" if named_first else "seal.json")
    root=LOCAL.parents[1]
    runtime=[]
    for name,expected in read(selected_spec)["files"].items():
        actual=(selected_spec.parent/name).resolve()
        if not actual.is_relative_to(root) or sha(actual)!=expected:
            raise ValueError(actual)
        relative=actual.relative_to(root)
        published=DIP/relative
        old_hash=sha(published) if published.is_file() else None
        runtime.append(dict(path=relative.as_posix(),sha256=expected,archived_sha256=old_hash,
                            identical_to_archived=old_hash==expected))
    runtime_file=HERE/("runtime-files-named-first.json" if named_first else "runtime-files.json")
    write(runtime_file,runtime)
    result = dict(exact=exact,parent=(read(parent_file) if parent_file.exists() else {"sha256":sha(RL/"wave4/seal.json")}),
            runtime_manifest_sha256=sha(runtime_file),
            assets=assets,selection=selection,official=official,
            checked_originals=len(original),changed_originals=changed_originals,
            training_pick=dict(maps=len(pick),arms=sum(len(read(f)["arms"]) for f in pick),differing=different_pick),
            official_trace_counts=sum(r["count"] for r in official.values()),
            official_steps=sum(r["steps"] for r in official.values()),
            selection_trip_count=sum(r["count"] for r in selection.values()),
            selection_steps=sum(r["steps"] for r in selection.values()))
    if training is not None:
        result["training_changes"]=training
    tape_file=HERE/("score-tapes-named-first.json" if named_first else "score-tapes.json")
    write(tape_file,tape_rows)
    result["score_tapes_sha256"]=sha(tape_file)
    write(HERE/("comparison-named-first.json" if named_first else "comparison.json"),result)
    print(json.dumps({k:result[k] for k in ("exact","checked_originals","official_trace_counts",
                "official_steps","selection_trip_count","selection_steps","score_tapes_sha256")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--named-first",action="store_true")
    main(p.parse_args().named_first)
