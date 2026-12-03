"""Freeze one terminal-return candidate per family and check two physical training hundreds."""
import argparse
import importlib
import json
import sys

from choose_wave6 import version_totals
from choose_wave7 import shortlist
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put


MODULES = {"group": "group_policy", "navigator": "reconstructed_mode", "frontier": "frontier_model", "descent": "descent_policy", "atlas": "global_atlas", "rotor":"rotor_policy","orientation":"orientation_policy","rotor-return":"rotor_return_policy","passage":"passage_policy","initial-scenario":"initial_scenarios","lattice":"motif_routes"}
STARTS = (10100, 11200)
MODULES["decision-tree"]="feedback_tree"
MODULES["early-physical"]="early_physical_policy"
MODULES["resource-sensitivity"]="resource_sensitivity"
MODULES["automaton-tutor"]="tutor_student"
MODULES["recovery"]="recovery_student"
MODULES["twin-student"]="twin_student"
MODULES["second-leg"]="second_leg"
MODULES["landmark-router"]="landmark_router"
MODULES["fuel-gradient"]="fuel_walk_policy"
MODULES["walk-grammar"]="walk_grammar"
MODULES["budget-risk"]="budget_risk"
MODULES["exit-distribution"]="exit_distribution"
MODULES["first-refuel"]="first_refuel_policy"
MODULES["mixed-budget"]="mixed_budget"
MODULES["capacity-policy"]="capacity_policy"
MODULES["capacity-causal"]="capacity_causal"
MODULES["observable-lookahead"]="observable_policy"
MODULES["early-probe"]="probe_student"
MODULES["density-worlds"]="density_policy"
MODULES["sequential-returns"]="sequential_policy"
MODULES["pocket-policy"]="pocket_policy"
MODULES["early-pocket"]="early_pocket"
MODULES["fuel-repair-bridge"]="fuel_repair_bridge"
MODULES["necessary-order"]="necessary_order"
MODULES["credit-return"]="credit_policy"
MODULES["exit-frontier"]="frontier_return_policy"
MODULES["combined-credit"]="combined_credit_policy"


def freeze(family, out):
    choices = shortlist(family)
    pick = version_totals(family, "pick", 100)
    fit = version_totals(family, "fit", 80)
    assert set(choices) <= set(pick)
    eligible = [k for k in choices[1:] if pick[k]["wins"] >= pick[0]["wins"]]
    winner = max(eligible, key=lambda k: (pick[k]["wins"], fit[k]["wins"], -k), default=None)
    plan = family+"-plan.json" if family not in ("group","navigator") else "terminal-navigation-plan.json"
    files = [SURVEY / (MODULES[family] + ".py"), HERE / plan]
    if family == "group":
        files.extend(SURVEY / name for name in ("group-half.pt", "group-final.pt", "clone-wave4.pt"))
    if family == "frontier":
        files.append(SURVEY / "loss-frontier.pt")
    if family == "descent":
        files.append(SURVEY / "descent_proof.dll")
    if family == "atlas":
        files.append(SURVEY / "global-atlas.pt")
    if family == "rotor":
        files.append(SURVEY / "rotor.pt")
    if family=="rotor-return":
        files.extend([SURVEY/"rotor-return.pt",HERE/"rotor-return-hold/manifest.json"])
    if family=="passage":
        files.extend([SURVEY/"passage.pt",SURVEY/"passage.dll",HERE/"passage-hold/manifest.json"])
    if family=="initial-scenario":
        files.extend([SURVEY/"initial-scenarios.pt",SURVEY/"initial_worlds.dll",SURVEY/"paths.bin",
                      HERE/"initial-scenario-hold/manifest.json"])
    if family=="lattice":
        files.extend([SURVEY/"motif_routes.dll",HERE/"lattice-hold/manifest.json"])
    if family=="decision-tree":
        files.extend([SURVEY/"probe_tree.dll",SURVEY/"probe-tree.bin",HERE/"decision-tree-hold/manifest.json"])
    if family=="early-physical":
        files.extend([SURVEY/"early-physical-weights.npz",HERE/"early-physical-hold/manifest.json"])
    if family=="resource-sensitivity":
        files.extend([SURVEY/"sensitivity-rank.npy",HERE/"resource-sensitivity-hold/manifest.json"])
    if family=="automaton-tutor":
        files.extend([SURVEY/"tutor-student.pt",HERE/"automaton-tutor-hold/manifest.json"])
    if family=="recovery":
        files.extend([SURVEY/"recovery-student.pt",HERE/"recovery-hold/manifest.json"])
    if family=="second-leg":
        files.extend([SURVEY/"second-leg.pt",SURVEY/"recovery_student.py",HERE/"second-leg-hold/manifest.json"])
    if family=="landmark-router":
        files.extend([SURVEY/"landmark-router-trees.json",SURVEY/"opening_model.py",SURVEY/"opening.pt",
                      HERE/"landmark-router-hold/manifest.json"])
    if family=="fuel-gradient":
        files.extend([SURVEY/"fuel-walk-rank.npz",SURVEY/"fuel_walks.dll",SURVEY/"fuel_gate.py",
                      HERE/"fuel-gradient-hold/manifest.json"])
    if family=="walk-grammar":
        files.extend([SURVEY/"walk-grammar-rank.npz",SURVEY/"walk-turns.bin",SURVEY/"walk_grammar.dll",
                      SURVEY/"fuel_walks.dll",SURVEY/"fuel_walk_policy.py",SURVEY/"fuel_gate.py",
                      HERE/"walk-grammar-hold/manifest.json"])
    if family=="twin-student":
        files.extend([SURVEY/"recovery_student.py",SURVEY/"twin-original.pt",SURVEY/"twin-augmented.pt",
                      HERE/"twin-student-hold/manifest.json"])
    if family in ("budget-risk","exit-distribution","first-refuel"):
        files.extend([SURVEY/name for name in ("budget-risk.pt","exit_costs.dll","fuel_walk_policy.py",
                      "fuel-walk-rank.npz","fuel_walks.dll","walk_grammar.py","walk_grammar.dll",
                      "walk-turns.bin","walk-grammar-rank.npz","fuel_gate.py")])
        files.append(HERE/(family+"-hold")/"manifest.json")
        if family=="exit-distribution":files.extend([SURVEY/"budget_risk.py",SURVEY/"exit-distribution.pt"])
        if family=="first-refuel":
            files.extend(SURVEY/name for name in ("first_refuel.py","budget_risk.py","conditioned_trees.py",
                         "conditioned_trees.dll","closed_loop_proof.py","next_readings.dll"))
    if family=="mixed-budget":
        files.extend(SURVEY/n for n in ("mixed_worlds.py","mixed_worlds.dll","first_refuel.py","paths.bin","mixed-budget-weights.npz"))
        files.append(HERE/"mixed-budget-hold/manifest.json")
    if family=="capacity-policy":
        files.extend(SURVEY/n for n in ("capacity_worlds.py","capacity_worlds.dll","paths.bin"))
        files.append(HERE/"capacity-policy-hold/manifest.json")
    if family=="capacity-causal":
        files.extend(SURVEY/n for n in ("capacity_worlds.py","capacity_worlds.dll","first_refuel.py","capacity-causal-weights.npz","paths.bin"))
        files.append(HERE/"capacity-causal-hold/manifest.json")
    if family=="observable-lookahead":
        files.extend(SURVEY/n for n in ("observable_lookahead.py","observable_lookahead.dll","paths.bin"))
        files.append(HERE/"observable-lookahead-hold/manifest.json")
    if family=="early-probe":
        files.extend(SURVEY/n for n in ("early-probe-heads.pt","first_refuel.py","goal_model.py","directional.py","goal_data.dll"))
        files.append(HERE/"early-probe-hold/manifest.json")
    if family=="density-worlds":
        files.extend(SURVEY/n for n in ("layout_weights.py","layout_density.dll","density-ratios.npz","paths.bin"))
        files.extend([HERE/"density-worlds-hold/manifest.json",HERE/"density-physics-menu.json"])
    if family=="sequential-returns":
        files.extend(SURVEY/n for n in ("sequential-heads.npz","capacity_causal.py","capacity_worlds.py","capacity_worlds.dll","first_refuel.py","paths.bin"))
        files.extend([HERE/"sequential-returns-hold/manifest.json",HERE/"sequential-physics-menu.json"])
    if family=="pocket-policy":
        files.extend([SURVEY/"first_refuel.py",SURVEY/"resource_pockets.dll",HERE/"pocket-policy-hold/manifest.json"])
    if family=="early-pocket":
        files.extend(SURVEY/n for n in ("first_refuel.py","resource_pockets.dll","pocket_policy.py","growth_sampling.py",
                                        "growth_sampler.dll","layout_density.dll","layout_weights.py","paths.bin","early-pocket.pt"))
        files.append(HERE/"early-pocket-hold/manifest.json")
    if family=="fuel-repair-bridge":
        files.extend(SURVEY/n for n in ("first_refuel.py","walk_grammar.py","fuel_walk_policy.py","walk-turns.bin",
                                        "walk_grammar.dll","walk-grammar-rank.npz","fuel_walks.dll","paths.bin"))
        files.append(HERE/"fuel-repair-bridge-hold/manifest.json")
    if family=="necessary-order":
        files.extend(SURVEY/n for n in ("first_refuel.py","walk_grammar.py","fuel_walk_policy.py","walk-turns.bin",
                    "walk_grammar.dll","walk-grammar-rank.npz","fuel_walks.dll","fuel-walk-rank.npz","fuel_gate.py",
                    "paths.bin","fuel_repair_bridge.py","service_order_bound.py","layout_weights.py","layout_density.dll",
                    "growth_sampling.py","growth_sampler.dll"))
        files.append(HERE/"necessary-order-hold/manifest.json")
    if family=="credit-return":
        files.extend(SURVEY/n for n in ("credit-return-weights.npz","capacity_causal.py","capacity_worlds.py","capacity_worlds.dll","first_refuel.py","paths.bin"))
        files.append(HERE/"credit-return-hold/manifest.json")
    if family=="exit-frontier":
        files.extend([SURVEY/"exit_frontier_policy.py",SURVEY/"exit_frontiers.dll",
                      HERE/"exit-frontier-hold/manifest.json",HERE/"departure/train-phase-weights.json"])
    if family=="combined-credit":
        files.extend([SURVEY/"combined-credit-weights.npz",SURVEY/"combined_action.py",
                      HERE/"composition_entry.py",HERE/"combined-credit-hold/manifest.json"])
    selection = dict(family=family, winner=winner,
                     selection={i: [fit[i]["wins"], pick[i]["wins"]] for i in choices},
                     parameters=None if winner is None else pick[winner]["parameters"],
                     hashes={str(p.relative_to(HERE)): digest(p) for p in files})
    put(out / "selection.json", encode(selection))
    if family == "combined-credit":
        from combined_credit_confirmation import registration
        registration(out, create=True)
    print(selection, flush=True)


def evaluate(family, out):
    if family == "combined-credit":
        from combined_credit_confirmation import run
        return run(out)
    sys.path.insert(0, str(SURVEY))
    policy = importlib.import_module(MODULES[family])
    from grouped_search import drive
    from runtime import env_for
    import torch
    torch.set_num_threads(1)
    record = json.loads((out / "selection.json").read_bytes())
    for path, value in record["hashes"].items():
        assert digest(HERE / path) == value
    k = record["winner"]
    if k is None:
        return
    parameters = policy.options()
    assert json.loads(json.dumps(parameters[k])) == record["parameters"]
    raw = (ROOT / "results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    blocks = []
    events = []
    starts = {"frontier":(10300,11400),"descent":(10200,11300),"atlas":(10600,11700),"rotor":(10700,11600),"orientation":(10800,11800)}.get(family,STARTS)
    if family in ("frontier","atlas"):
        end=6000 if family=="atlas" else 2000
        train = {json.loads(line)["geometry"] for line in raw[:end]}
        assert all(json.loads(line)["geometry"] not in train for start in starts for line in raw[start:start+100])
    if family in ("rotor-return","passage","initial-scenario","lattice","decision-tree","early-physical","resource-sensitivity","automaton-tutor","recovery","twin-student","second-leg","landmark-router","fuel-gradient","walk-grammar","budget-risk","exit-distribution","first-refuel","mixed-budget","capacity-policy","capacity-causal","observable-lookahead","early-probe","density-worlds","sequential-returns","pocket-policy","early-pocket","fuel-repair-bridge","necessary-order","credit-return","exit-frontier","combined-credit"):
        banks=HERE/(family+"-hold")
        meta=json.loads((banks/"manifest.json").read_bytes())["banks"]
        trials=[]
        for n,info in sorted(meta.items()):
            assert digest(banks/n)==info["sha256"]
            trials.append((info["seed"],(banks/n).read_bytes().splitlines()))
    else:trials=[(start,raw[start:start+100]) for start in starts]
    for start,rows in trials:
        baseline = candidate = rescued = lost = 0
        for line in rows:
            r = json.loads(line)
            drive(env_for(r), r, [0, k], family, parameters, policy.scores, out)
            logs = [json.loads((out/f'{r["name"]}.{idx}.json').read_bytes()) for idx in (0,k)]
            assert all(e["geometry"] == r["geometry"] and len(bytes.fromhex(e["actions"])) == e["steps"] for e in logs)
            a,b = [e["outcome"] == "SUCCESS" for e in logs]
            baseline += a
            candidate += b
            rescued += b and not a
            lost += a and not b
            events.append([r["geometry"], a, b])
        blocks.append(dict(start=start, baseline=baseline, candidate=candidate, rescued=rescued, lost=lost))
        print(blocks[-1], flush=True)
    assert len({e[0] for e in events}) == 200
    gains = [b["candidate"] - b["baseline"] for b in blocks]
    put(out / "decision.json", encode(dict(selection=digest(out/"selection.json"), blocks=blocks,
        qualified=min(gains)>=0 and sum(gains)>=4, episodes=events)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=["freeze","evaluate","register-existing","verify-existing"])
    p.add_argument("family", choices=MODULES)
    p.add_argument("--workers", type=int, default=1, help="workers for verified replay of existing combined-credit pairs")
    args = p.parse_args()
    folder = HERE / "terminal-confirmation" / args.family
    folder.mkdir(parents=True, exist_ok=True)
    if args.operation in ("register-existing","verify-existing"):
        if args.family != "combined-credit" or args.workers < 1:
            p.error("legacy registration/replay requires combined-credit and a positive worker count")
        from combined_credit_confirmation import registration, run
        if args.operation == "register-existing":
            registration(folder, create=True, require_legacy=True)
        else:
            run(folder, replay=True, workers=args.workers)
    else:
        (freeze if args.operation == "freeze" else evaluate)(args.family, folder)
