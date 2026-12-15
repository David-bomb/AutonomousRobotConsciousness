"""Open archived outcomes only after simulation. Preserve differences by map and by action."""
import argparse
from collections import Counter
import gzip
import json
from itertools import zip_longest
import zipfile
from prepare import OUT, RUN, WIT, sha, write
from w36_runtime import BRANCH, BRANCH_OUT, RELEASE, RL


def read(path):
    return json.loads(path.read_bytes())


def compare_selection():
    data, details = {},[]
    fresh=BRANCH_OUT/"selection-trips"
    for label in ("pick","hold-1","hold-2","dev","1","2","3","4"):
        worker=label not in ("dev","1","2","3","4")
        archive=(WIT/(label+"-raw.zip")) if worker else (RUN/"transfer-runs-36.zip")
        with zipfile.ZipFile(archive) as z:
            counters=Counter()
            paths=sorted((fresh/label).glob("*.json"))
            assert len(paths)==100
            for p in paths:
                record=read(p)
                old=json.loads(z.read(("" if worker else "transfer-runs-36/")+label+"/"+p.name))
                assert old["geometry"]==record["geometry"]
                for arm,n in record["runs"].items():
                    ref=old["arms" if worker else "runs"][arm]
                    keys=["actions","outcome","steps","refuels","repairs"]+(["changed"] if worker else [])
                    changed=[k for k in keys if n[k]!=ref[k]]
                    counters["trips"]+=1
                    counters["exact"]+=int(not changed)
                    counters["same_outcome"]+=int("outcome" not in changed)
                    counters["same_actions"]+=int("actions" not in changed)
                    if changed:
                        details.append(dict(label=label,id=record["id"],arm=arm,changed=changed,
                                            outcomes=[ref["outcome"],n["outcome"]]))
            data[label]=dict(counters)
    pick=read(BRANCH_OUT/"pick-decision.json");old=read(WIT/"freeze.json")
    write(BRANCH_OUT/"selection-comparison.json",dict(trips=data, differences=details,
          all_pick_ranks_exact=all(old["ranking"][k]==v for k,v in pick["ranking"].items()),
          same_winner=pick["winner"]==old["winners"]["nearest"],
          same_package=pick["sha256"]==old["physical_arms"]["nearest"]["sha256"]))
    print(data,flush=True)


def compare_control(original_config=False):
    results=BRANCH_OUT/"original-config" if original_config else BRANCH_OUT
    release=RL/"wave36-original-config" if original_config else RELEASE
    new=results/"control";old=RUN/"wave36-control"
    outcomes={};maps=[]
    for bank in ("dev","I","II","III"):
        counts=Counter()
        files=sorted((new/bank).glob("*.jsonl.gz"))
        assert len(files)==100 and {p.name for p in files}=={p.name for p in (old/bank).glob("*.jsonl.gz")}
        for p in files:
            ref=old/bank/p.name
            mismatch=Counter()
            first_action=None
            with gzip.open(p,"rb") as ns,gzip.open(ref,"rb") as os:
                h,old_h=json.loads(next(ns)),json.loads(next(os))
                assert all(h[k]==old_h[k] for k in h if k!="seal_sha256")
                nf=of=None
                for step,(a,b) in enumerate(zip_longest(ns,os),1):
                    aa=json.loads(a) if a else None
                    bb=json.loads(b) if b else None
                    if isinstance(aa,dict):nf=aa
                    if isinstance(bb,dict):of=bb
                    if a==b:continue
                    if isinstance(aa,list) or isinstance(bb,list):
                        left=aa if isinstance(aa,list) else None
                        right=bb if isinstance(bb,list) else None
                        if left is None or right is None:
                            mismatch["unpaired_steps"]+=1
                        else:
                            mismatch["sensor_steps"]+=int(left[:9]!=right[:9])
                            mismatch["score_steps"]+=int(left[9]!=right[9])
                            mismatch["action_steps"]+=int(left[10]!=right[10])
                            mismatch["transition_steps"]+=int(left[11:]!=right[11:])
                            if left[10]!=right[10] and first_action is None:first_action=step
            assert nf and of
            actions=nf["actions_sha256"]==of["actions_sha256"]
            final=nf["final"]==of["final"]
            scores=(mismatch["score_steps"]==mismatch["unpaired_steps"]==0)
            trace=final and nf["labels"]==of["labels"] and not sum(mismatch.values())
            counts.update(maps=1,success=int(nf["final"]["outcome"]=="SUCCESS"),same_terminal=int(final),
                          same_outcome=int(nf["final"]["outcome"]==of["final"]["outcome"]),
                          same_action_tape=int(actions),same_scores=int(scores),same_trace=int(trace),
                          same_gzip=int(sha(p)==sha(ref)),steps=nf["final"]["steps"])
            if BRANCH=="rebuilt-parent":
                won=nf["final"]["outcome"]=="SUCCESS"
                previously_won=of["final"]["outcome"]=="SUCCESS"
                counts.update(gained_finishes=int(won and not previously_won),lost_finishes=int(previously_won and not won))
            maps.append(dict(id=h["id"],bank=bank,geometry=h["geometry"],outcome=nf["final"]["outcome"],
                             previous_outcome=of["final"]["outcome"],steps=nf["final"]["steps"],
                             actions_sha256=nf["actions_sha256"],previous_actions_sha256=of["actions_sha256"],
                             same_trace=trace,same_scores=scores,first_different_action=first_action,
                             different={k:v for k,v in mismatch.items() if v}))
        outcomes[bank]=dict(counts)
        print(bank,dict(counts),flush=True)
    write(results/"control-comparison.json",dict(banks=outcomes,episodes=maps,seal=sha(release/"seal.json"),
          archive_seal=sha(RUN/"wave36/seal.json"),same_summary=sha(new/"summary.json")==sha(old/"summary.json"),
          same_episodes=sha(new/"episodes.json")==sha(old/"episodes.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["selection","control"])
    p.add_argument("--original-config",action="store_true")
    args=p.parse_args()
    if args.phase=="control":compare_control(args.original_config)
    else:compare_selection()
