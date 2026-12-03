"""Summarize registered IV runs without new environment calls."""
import json
from pathlib import Path
from statistics import mean

RUN = Path(__file__).resolve().parent/"runs"


def load(name):
    return json.loads((RUN/name).read_bytes())


def rows(name):
    return [json.loads(l) for l in (RUN/name).read_bytes().splitlines()]


def rate(r):
    n = r["eligible"]
    return dict(eligible=n,finite_signs=r["all_n"],prior=r["all_prior_brier"],conditional=r["all_conditional_brier"],
                improvement=r["all_prior_brier"]-r["all_conditional_brier"],
                prior_acc=r["all_prior_accuracy"],conditional_acc=r["all_conditional_accuracy"],
                mask_cover=r["mask_covered"]/n,pair_cover=r["pair_covered"]/n,
                mean_hypotheses=r["hypotheses_sum"]/n,different_distribution=r["different_distribution"],
                different_command=r["different_command"])


def main():
    held = load("IV01/held-summary.json")
    maps = [r["metrics"] for r in rows("IV01/held-per-map.jsonl") if r["metrics"]]
    selection = load("IV04/selection.json")
    n = selection["batch"]
    summary = dict(held_sign=rate(held["all"]),held_by_kind={s:{m:held["all"][f"{s}_{m}_brier"]
                   for m in ("prior","conditional")} for s in "FR"},
                   held_macro_gain=mean(r["all_prior_brier"]-r["all_conditional_brier"] for r in maps),
                   behavior=load("IV01/behavior.json"),selection=selection)
    modes = {"g05":"IV02/g05","prior":"IV02/prior","conditional":"IV02/conditional",f"rl-{n:02}":f"IV04/rl-{n:02}"}
    summaries = {k:load(v+"-vs-g05.json") for k,v in modes.items()}
    summary["physical"] = {k:r["overall"] for k,r in summaries.items()}
    summary["families"] = {family:{k:r["by_family"][family]["wins"] for k,r in summaries.items()}
                           for family in summaries["g05"]["by_family"]}
    paired = load("IV02/conditional-vs-prior.json")
    summary["choice_effect"] = paired["overall"]
    summary["changed_finish"] = [q for q in paired["pairs"] if (q["left"]=="SUCCESS")!=(q["right"]=="SUCCESS")]
    summary["transfer"] = {mode:{k:rate(v) for k,v in load(f"{modes[mode]}-signs.json").items()
                                 if k in ("all","prev_equal","prev_different","any_prior_override","no_prior_override")}
                           for mode in ("prior","conditional",f"rl-{n:02}")}
    summary["snapshots_vs_initial"] = {str(b):load(f"IV04/rl-{b:02}-vs-initial.json")["overall"] for b in (8,16,24)}
    train = rows("IV03p/sampled.jsonl")+rows("IV03t/sampled.jsonl")
    updates = rows("IV03p/updates.jsonl")+rows("IV03t/updates.jsonl")
    summary["training"] = dict(episodes=len(train),commands=sum(r["steps"] for r in train),
        wins=sum(r["success"] for r in train),control_wins=sum(r["reward_control"]>0 for r in train),
        nonzero_advantages=sum(abs(r["advantage"])>1e-8 for r in train),
        peak_reserved=max(r["peak_reserved"] for r in updates),pilot=updates[0])
    with (RUN/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2)


if __name__=="__main__":
    main()
