"""Mirror the experiment programs, traces and frozen training artifacts into the Diplom experiment folder."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from prepare_wave3 import HERE, DIP, ROOT, digest
from stage_wave4 import install


def archive(folder, expected, target):
    members = sorted(folder.glob("*.npz"))
    if len(members) != expected:
        raise ValueError(f"Expected {expected} samples in {folder}, found {len(members)}")
    members += sorted(folder.glob("*.json"))
    members += sorted(folder.glob("*.jsonl"))
    if not target.exists():
        partial=target.with_suffix(".partial")
        with ZipFile(partial,"w",compression=ZIP_DEFLATED,compresslevel=3) as stream:
            for source in members:
                stream.write(source,source.relative_to(HERE))
        partial.replace(target)
    with ZipFile(target) as stream:
        if len(stream.namelist()) != len(members):
            raise ValueError(f"Incomplete archive: {target}")
        for source in members:
            if stream.read(source.relative_to(HERE).as_posix()) != source.read_bytes():
                raise ValueError(f"Archive differs for {source}")


def document_bytes(src, destination):
    data = src.read_bytes()
    if src.suffix == ".svg":
        data = data.replace(b"\r\n", b"\n")
        def relocate(match):
            href = match.group(1).decode()
            linked = (src.parent / href).resolve()
            if not linked.is_relative_to(ROOT):
                return match.group()
            path = os.path.relpath(linked, destination.parent).replace(os.sep, "/")
            return b'xlink:href="' + path.encode() + b'"'
        return re.sub(rb'xlink:href="([^"]+)"', relocate, data)
    data = data.replace(b"../../../../University/Diplom/results/", b"../")
    data = data.replace(b"../diplom-rl90-local-analogues/local-fuel/release/", b"local-analogues/local-fuel/")
    for folder in ("public-routes", "raw-replication", "episode-search", "mandatory-descent",
                   "witness-exit", "relabel-descent", "witness-pairs"):
        data = data.replace(("../diplom-rl90-" + folder + "/").encode(), (folder + "/").encode())
    return data


def install_plan(jobs, commit=False, check=False):
    """Check every destination before replacing any, including staged deletions and ignored files."""
    git = ["git", "-C", str(ROOT)]
    scope = DIP.relative_to(ROOT).as_posix()
    tracked = set(subprocess.check_output(git + ["ls-files", "-z", "--", scope]).decode().split("\0"))
    entries = subprocess.check_output(git + ["status", "--porcelain=v1", "--no-renames",
        "--untracked-files=all", "-z", "--", scope]).decode().split("\0")
    dirty = {entry[3:]: entry[:2] for entry in entries if entry}
    pending = []
    conflicts = []
    for dst, src in jobs.items():
        wanted = digest(src)
        current = digest(dst) if dst.is_file() else None
        if dst.is_relative_to(DIP):
            name = dst.relative_to(ROOT).as_posix()
            status = dirty.get(name, "  ")
            if commit and status[0] not in (" ", "?"):
                conflicts.append(name)
                continue
            protected = name in dirty or (current is not None and name not in tracked)
        else:
            protected = current is not None
        if current == wanted:
            continue
        if protected:
            conflicts.append(str(dst))
        else:
            pending.append((src, dst, wanted, current))
    if conflicts:
        raise ValueError("Local changes in publication targets: " + ", ".join(conflicts))
    if not check:
        for src, dst, wanted, previous in pending:
            install(src, dst, wanted, previous=previous)
    return len(pending)


def publish(commit, check, work):
    branch=subprocess.check_output(["git","-C",str(ROOT),"branch","--show-current"],text=True).strip()
    if branch != "RL-2steps":
        raise ValueError(f"Unexpected publication branch: {branch}")
    jobs = {}
    survey=HERE/"survey"
    files=[".gitattributes","early-experiments.md","progress.md","wave5-plan.json","wave5-shortlist.json","wave5-candidates.json",
           "wave6-plan.json","wave7-plan.json","fresh-development.json","fresh_compare.py","generate_development.py",
           "choose_wave5.py","compare_wave5.py","choose_wave6.py","compare_wave6.py","choose_wave7.py",
           "final_entry.py","register_promoted.py","stage_promoted.py","publish_training.py","archive_next.py","paired-training.zip"]
    programs=["paired_continuations.py","counterfactual_actor.py","paired-actor.pt","paired-actor.json",
              "opening_data.cpp","opening_data.dll","build_opening.cmd","fit_opening.py","opening_model.py","opening.pt",
              "opening-samples.json","opening-fit.json","grammar.cpp","grammar.dll","build_grammar.cmd","grammar_policy.py",
              "grammar.bin","grammar-fit.json","grammar-probe.json","train_physical_switch.py","physical_switch.py",
              "clone_wave4.py","clone-wave4.pt","clone-wave4.json","composed.py","search.py","grouped_search.py","grouped-check.json",
              "advantage_update.py","advantage.pt","advantage.json","field_data.cpp","field_data.dll","build_field.cmd",
              "collect_fields.py","field_policy.py","fit_fields.py","field-samples.json"]
    files.extend("survey/"+name for name in programs)
    files.extend(["run_qualified.py","wave5-decision.json","wave9-plan.json","wave9-candidates.json",
        "first_combined.py","prepare_wave9.py","topology-transfer-plan.json","evaluate_topology.py",
        "topology_entry.py","register_topology.py","landmark-plan.json","landmark_trials.py","fit_landmarks.py",
        "confirm_landmarks.py","shield-plan.json","shield_trials.py"])
    files.extend("survey/"+n for n in ("group_returns.py","group_policy.py","group-returns.json","group-final.pt","group-half.pt",
        "check_group.py","group-audit.json","landmark_experts.py","range_proof.cpp","range_proof.dll",
        "build_range_proof.cmd","audit_range_proof.py","range-proof-audit.json","range_shield.py","known_return.py",
        "profile_returns.py"))
    files.extend(p.relative_to(HERE).as_posix() for p in sorted((HERE/"topology-central").glob("*.json*")))
    files.extend(["wave11-plan.json","wave11-candidates.json","compare_probe.py","probe_entry.py","check_entry.py",
                  "terminal-navigation-plan.json","confirm_terminal.py","frontier-plan.json","register_shield.py","shield_entry.py",
                  "survey/reconstructed_mode.py","survey/loss_frontier.py","survey/fit_frontier.py","survey/frontier_model.py"])
    files.extend(p.relative_to(HERE).as_posix() for p in sorted((HERE/"shield-results").glob("*.json*")))
    files.extend(["dev_receipt.py","compare_margin.py","wave12-plan.json","wave13-plan.json","wave13-candidates.json",
                  "compare_opening.py","opening_stack_entry.py","descent-plan.json","atlas-plan.json","rotor-plan.json",
                  "pack_training_evidence.py","survey/audit_frontier.py","survey/frontier-audit.json",
                  "survey/profile_known_exit.py","survey/known-exit-profile.json","survey/descent_proof.cpp","survey/descent_proof.dll",
                  "survey/descent_policy.py","survey/build_descent.cmd","survey/audit_descent.py","survey/descent-audit-fit.json",
                  "survey/global_atlas.py","survey/atlas_data.py","survey/fit_atlas.py","survey/global-atlas.pt",
                  "survey/global-atlas-fit.json","survey/rotor_policy.py","survey/fit_rotor.py","survey/check_rotor.py",
                  "late-opportunity-plan.json","survey/late_opportunities.py","late-sequence-plan.json","survey/late_sequences.py",
                  "audit_late.py","wave14-plan.json","wave14-candidates.json","compare_origin.py","orientation-plan.json",
                  "survey/orientation_policy.py","survey/check_orientation.py","survey/orientation-audit.json",
                  "data-and-selection.md","publish_witness.py","rotor-return-plan.json",
                  "survey/rotor_returns.py","survey/check_rotor_returns.py","survey/fit_rotor_returns.py",
                  "survey/rotor_return_policy.py"])
    for name in ("survey/rotor-return.pt","survey/rotor-return-fit.json","survey/rotor-return-audit.json"):
        if (HERE/name).is_file():files.append(name)
    files.extend(["passage-plan.json","initial-branch-plan.json","initial-scenario-plan.json","lattice-plan.json",
                  "remembered-ranges-plan.json","survey/remembered_ranges.py","transfer-policy-plan.json","decision-tree-plan.json",
                  "audit_initial.py","run_policy_series.py","pack_selection_runs.py","selected_policy_entry.py","transfer_selected.py"])
    files.extend("survey/"+n for n in ("passage.cpp","passage.dll","build_passage.cmd","passage_policy.py","fit_passage.py",
        "initial_worlds.cpp","initial_worlds.dll","build_initial_worlds.cmd","initial_scenarios.py","fit_initial_scenarios.py",
        "initial_branches.py","motif_routes.cpp","motif_routes.dll","motif_routes.py","check_lattice.py","build_lattice.cmd",
        "feedback_tree.py","probe_tree.cpp","probe_tree.dll","build_probe_tree.cmd","check_probe_tree.py"))
    for n in ("passage.pt","passage-fit.json","initial-scenarios.pt","initial-scenarios-fit.json","initial-branch-audit.json",
              "lattice-audit-0-3000.json","lattice-audit-3000-6000.json","probe-tree-fit.json","probe-tree-audit.json","probe-tree.bin"):
        if (survey/n).exists():files.append("survey/"+n)
    for n in ("initial-branch-trips.zip","remembered-training-trips.zip","audit_memory_teacher.py",
              "survey/remembered-range-audit.json","early-physical-plan.json","survey/early_physical.py"):
        if (HERE/n).is_file():files.append(n)
    for n in ("audit_early_physical.py","early-physical-trips.zip","survey/early-physical-audit.json",
              "survey/automaton_tutor.py","automaton-tutor-plan.json","survey/tutor_student.py",
              "survey/fit_tutor_student.py","audit_tutor.py","survey/tutor-student.pt","survey/tutor-student-fit.json",
              "tutor-training-trips.zip","survey/tutor-physical-audit.json","resource-sensitivity-plan.json",
              "survey/resource_sensitivity.py","survey/fit_sensitivity.py","survey/sensitivity-rank.npy",
              "survey/sensitivity-fit.json","witness-transfer-plan.json","compare_witness.py",
              "recovery-plan.json","survey/recovery_rollin.py","survey/early_sequences.py",
              "audit_early_sequences.py","early-recovery-routes.zip","survey/early-recovery-audit.json",
              "survey/fit_recovery.py","survey/recovery_student.py","audit_recovery.py","seal_selected.py",
              "audit_branch_union.py","survey/single-change-union.json","wave32-candidates.json",
              "twin-observations-plan.json","survey/twin_trees.cpp","survey/build_twin_trees.cmd",
              "survey/twin_trees.dll","survey/twin_observations.py","audit_twins.py","twin-observations-600.zip",
              "survey/twin-audit-600.json","replicate_nearest.py","nearest-replication-plan.json",
              "wave36-candidates.json","wave36-decision.json",
              "twin-student-plan.json","survey/twin_student.py","survey/fit_twin_student.py","twin_geometry_inventory.py",
              "survey/twin-geometry-audit-2400.json","survey/twin-geometries-2400.txt","twin-observations-2400.zip",
              "survey/twin-audit-2400.json","survey/twin-original-fit.json","survey/twin-augmented-fit.json",
              "survey/twin-conflicts-2400.json","audit_twin_conflicts.py","landmark-router-plan.json",
              "make_replay_folder.py","survey/failure_gradients.py","survey/failure-gradients.json",
              "fuel-gradient-plan.json","survey/fuel_gate.py","survey/fuel_gradient_trials.py",
              "survey/build_fuel_walks.cmd","survey/fuel_walks.cpp","survey/fuel_walks.dll",
              "survey/fuel_walk_data.py","survey/fuel_walk_policy.py","survey/fit_fuel_walk.py",
              "audit_fuel_walks.py","survey/fuel-walk-audit.json","audit_fuel_gradient.py","survey/fuel-gradient-audit.json",
              "fuel-gradient-oracle-trips.zip","survey/fuel-walk-rank.npz","survey/fuel-walk-fit.json",
              "walk-grammar-plan.json","survey/build_walk_grammar.cmd","survey/walk_grammar.cpp","survey/walk_grammar.dll",
              "survey/walk_grammar.py","survey/walk_grammar_data.py","survey/walk-turns.bin","survey/walk-turns-fit.json",
              "audit_walk_grammar.py","survey/walk-grammar-audit.json","survey/walk-grammar-rank.npz","survey/walk-grammar-fit.json",
              "audit_walk_ranks.py","survey/walk-rank-audit.json","closed-loop-proof-plan.json",
              "survey/build_next_readings.cmd","survey/next_readings.cpp","survey/next_readings.dll",
              "survey/closed_loop_proof.py","survey/closed_loop_training.py","survey/closed-loop-audit.json",
              "closed-loop-diagnostic.zip","audit_next_readings.py","survey/next-readings-audit.json","bank_exclusions.py",
              "audit_budget_losses.py","survey/budget-loss-audit.json","survey/budget-loss-components.json",
              "budget-risk-plan.json","survey/budget_risk.py","survey/budget_risk_data.py","survey/fit_budget_risk.py",
              "survey/build_exit_costs.cmd","survey/exit_costs.cpp","survey/exit_costs.dll","survey/budget-risk.pt",
              "survey/budget-risk-fit.json","audit_exit_costs.py","survey/exit-cost-audit.json",
              "budget-oracle-plan.json","survey/budget_oracle_trips.py","audit_budget_oracle.py",
              "survey/budget-oracle-audit.json","budget-oracle-trips.zip",
              "audit_first_fuel_changes.py","survey/first-fuel-changes.json","exit-distribution-plan.json",
              "survey/exit_distribution.py","survey/exit_distribution_data.py","survey/fit_exit_distribution.py",
              "survey/exit-distribution-fit.json","survey/exit-distribution.pt",
              "audit_exit_transfer.py","survey/exit-distribution-transfer.json","survey/fuel_choice_viability.py",
              "survey/fuel-choice-viability.json",
              "conditioned-trees-plan.json","survey/conditioned_trees.cpp","survey/build_conditioned_trees.cmd",
              "survey/conditioned_trees.py","survey/conditioned_trees.dll","audit_conditioned_trees.py",
              "survey/conditioned-tree-audit.json",
              "first-refuel-plan.json","survey/first_refuel.py","survey/first_refuel_policy.py","audit_first_refuel.py",
              "survey/first-refuel-audit.json","survey/first_refuel_oracle.py","audit_refuel_oracle.py",
              "survey/first-refuel-oracle-audit.json","first-refuel-oracle-trips.zip","first-refuel-selection-trips.zip",
              "origin-witness-plan.json","survey/origin_witness.cpp","survey/build_origin_witness.cmd",
              "survey/origin_witness.dll","audit_origin_witness.py","survey/origin-witness-audit.json",
              "survey/origin_samples.cpp","survey/build_origin_samples.cmd","survey/origin_samples.dll",
              "survey/origin_samples.py","audit_origin_samples.py","survey/origin-samples-audit.json",
              "origin-policy-plan.json","survey/origin_vote_policy.py","origin_selection.py",
              "origin-selection/fit.json","origin-selection/selection.json","origin-selection/hold-1.json","origin-selection/hold-2.json",
              "origin-policy-hold/manifest.json","origin-policy-hold/separation.json","origin-policy-hold/block-1.jsonl",
              "origin-policy-hold/block-2.jsonl","origin-selection-trips.zip","audit_origin_selection.py","origin-selection/audit.json",
              "mixed-worlds-plan.json","survey/mixed_worlds.cpp","survey/build_mixed_worlds.cmd","survey/mixed_worlds.dll",
              "survey/mixed_worlds.py","audit_mixed_worlds.py","survey/mixed-worlds-audit.json","mixed-budget-plan.json",
              "mixed_budget_data.py","fit_mixed_budget.py","survey/mixed_budget.py","survey/mixed-budget-fit.json",
              "survey/mixed-budget-weights.npz","mixed-budget-selection-trips.zip","mixed-budget-training-labels.zip",
              "mixed-budget-hold/manifest.json","mixed-budget-hold/separation.json","mixed-budget-hold/block-1.jsonl",
              "mixed-budget-hold/block-2.jsonl","terminal-confirmation/mixed-budget/selection.json","terminal-confirmation/mixed-budget/decision.json",
              "station-capacity-plan.json","survey/station_capacity.h","survey/station_capacity.cpp","survey/build_station_capacity.cmd",
              "survey/station_capacity.dll","survey/station-capacity-audit.json","survey/station-wait-witness.json",
              "audit_station_capacity.py","audit_capacity_wait.py","capacity-worlds-plan.json","survey/capacity_worlds.py",
              "survey/capacity_worlds.cpp","survey/build_capacity_worlds.cmd","survey/capacity_worlds.dll",
              "audit_capacity_worlds.py","survey/capacity-worlds-audit.json",
              "capacity-policy-plan.json","survey/capacity_policy.py","capacity-policy-hold/manifest.json",
              "capacity-policy-hold/separation.json","capacity-policy-hold/block-1.jsonl","capacity-policy-hold/block-2.jsonl",
              "terminal-confirmation/capacity-policy/selection.json","terminal-confirmation/capacity-policy/decision.json",
              "capacity-policy-selection-trips.zip","depth-first-plan.json","survey/depth_first.cpp","survey/depth_first.dll",
              "survey/build_depth_first.cmd","audit_depth_first.py","survey/depth-first-audit.json","first-capacity-plan.json",
              "survey/first_capacity.h","survey/first_capacity.cpp","survey/first_capacity.dll","survey/first_capacity.py",
              "survey/build_first_capacity.cmd","audit_first_capacity.py","survey/first-capacity-audit.json",
              "audit_parallel_banks.py","parallel-bank-audit.json",
              "topology_checkpoint.py","joint-constraints-plan.json","survey/joint_constraints.py",
              "audit_joint_constraints.py","survey/joint-small.json","survey/joint-constraint-audit.json","joint-constraint-witnesses.zip",
              "generator-bounds-plan.json","survey/generator_bounds.py","survey/generator_query.py","audit_generator_bounds.py",
              "survey/generator-bounds-masks.json","survey/generator-bounds-audit.json","generator-bound-witnesses.zip",
              "joint-safe-plan.json","survey/joint_safe.py","joint_safe_trials.py","joint-safe-trials/lock.json",
              "joint-safe-trials/decision.json","joint-safe-training-trips.zip","constraint-requirements.txt",
              "audit_joint_safe_change.py","joint-safe-trials/certificate-audit.json","connected-witness-plan.json","audit_connect_witness.py",
              "survey/connect_witness.cpp","survey/connect_witness.dll","survey/build_connect_witness.cmd","survey/connected-witness-audit.json",
              "describe_connected_witness.py","draw_connected_witness.py","survey/connected-witness-examples-full.json","survey/connected-witness-example.png",
              "paired-exploration-plan.json","paired_exploration.py","survey/paired-exploration-audit.json",
              "audit_paired_exploration.py","survey/paired-exploration-independent.json","observable-lookahead-plan.json",
              "audit_observable_lookahead.py","survey/observable_lookahead.cpp","survey/observable_lookahead.py",
              "survey/build_observable_lookahead.cmd","survey/observable_lookahead.dll","survey/observable-lookahead-audit.json",
              "survey/observable_policy.py","observable-lookahead-hold/manifest.json","observable-lookahead-hold/separation.json",
              "observable-lookahead-hold/block-1.jsonl","observable-lookahead-hold/block-2.jsonl","observable-lookahead-selection-trips.zip",
              "terminal-confirmation/observable-lookahead/selection.json","terminal-confirmation/observable-lookahead/decision.json",
              "early-probe-labels-plan.json","early_probe_labels.py","survey/probe_labels.cpp","survey/build_probe_labels.cmd","survey/probe_labels.dll",
              "survey/early-probe-labels-2400.json",
              "early-probe-plan.json","fit_early_probe.py","survey/probe_student.py","survey/early-probe-heads.pt","survey/early-probe-fit.json",
              "second-loss-plan.json","second_loss.py","second-loss-trips.zip","survey/second-loss-audit.json",
              "connected-exchanges-plan.json","connected_exchanges.py","survey/connected_exchanges.cpp","survey/build_connected_exchanges.cmd",
              "survey/connected_exchanges.dll","survey/connected-exchanges-600.json","survey/connected-exchanges-2400.json","connected-exchange-labels.zip",
              "finish_connected_exchanges.py","survey/connected-exchanges-decision.json","density-worlds-plan.json",
              "audit_dfs_probability.py","density_world_data.py","survey/layout_weights.py","survey/layout_density.cpp",
              "survey/build_layout_density.cmd","survey/density_draw.inc","survey/layout_density.dll","survey/dfs-probability-audit.json",
              "fit_density_worlds.py","survey/density-ratios.npz","survey/density-ratios-fit.json",
              "recheck_density_held.py","survey/density-ratios-held-public.json",
              "audit_late_banks.py","late-map-separation.json","finish_topology.py",
              "replicate_belief.py","landmark-probability-plan.json","landmark_probability_pilot.py",
              "landmark-probability-reset.zip","survey/landmark-probability-reset.json",
              "landmark_probability.py","audit_landmark_probability.py","survey/landmark_likelihood.cpp","survey/landmark_likelihood.dll",
              "survey/build_landmark_likelihood.cmd","survey/landmark-probability-audit.json","landmark-weighted-reset.zip","survey/landmark-weighted-reset.json",
              "audit_belief_gate.py","belief-rollout-gate.json",
              "plot_period_two.py","period-two-comparison.png",
              "external-filters-transfer-plan.json","finish_sequential.py",
              "audit_extra_blocks.py","extra-map-separation-pocket.json","extra-map-separation-public-routes.json",
              "known-finish-plan.json","known_finish.py","survey/known-finish-audit.json","known-finish-evidence.zip",
              "inferred-finish-plan.json","inferred_finish.py","survey/inferred-finish-audit.json","inferred-finish-evidence.zip",
              "growth-sampler-plan.json","survey/growth_sampler.cpp","survey/growth_sampler.dll","survey/build_growth_sampler.cmd",
              "survey/growth_sampling.py","audit_growth_sampling.py","survey/growth-sampler-audit.json",
              "growth_pilot.py","survey/growth-pilot-160.json","growth-pilot-160.zip",
              "skip-return-plan.json","skip_return_screen.py","skip-return-screen.zip","survey/skip-return-screen.json",
              "pocket-before-fuel-plan.json","pocket_before_fuel.py","pocket-before-fuel.zip","survey/pocket-before-fuel.json",
              "early-pocket-plan.json","early_pocket_data.py","fit_early_pocket.py","survey/early_pocket.py","survey/early-pocket-fit.json","survey/early-pocket.pt",
              "early-pocket-hold/manifest.json","early-pocket-hold/separation.json","early-pocket-hold/block-1.jsonl","early-pocket-hold/block-2.jsonl","extra-map-separation-early-pocket.json",
              "extra-map-separation-local-analogues.json","early-pocket-training-labels.zip","early-pocket-selection-trips.zip",
              "terminal-confirmation/early-pocket/selection.json","terminal-confirmation/early-pocket/decision.json","terminal-confirmation/early-pocket/independent-replay.json",
              "uniform-tree-path-plan.json","survey/uniform_tree_paths.py","audit_uniform_paths.py","survey/uniform-tree-path-audit.json",
              "uniform_path_pilot.py","uniform-path-pilot.zip","survey/uniform-path-pilot.json",
              "fuel-repair-bridge-plan.json","audit_fuel_bridge.py","survey/fuel_repair_bridge.py","survey/fuel-repair-bridge-audit.json",
              "fuel-repair-bridge-witnesses.zip","fuel-repair-bridge-hold/manifest.json","fuel-repair-bridge-hold/separation.json",
              "fuel-repair-bridge-hold/block-1.jsonl","fuel-repair-bridge-hold/block-2.jsonl","extra-map-separation-fuel-repair-bridge.json",
              "fuel-repair-bridge-selection-trips.zip","terminal-confirmation/fuel-repair-bridge/selection.json",
              "public_route_transfer.py","public-route-transfer.json","extra-map-separation-service-options.json",
              "joint-tree-gauges-plan.json","audit_joint_trees.py","survey/joint_tree_gauges.py","survey/joint-tree-gauges-audit.json",
              "joint_tree_pilot.py","survey/joint-tree-pilot.json","joint-tree-pilot.zip",
              "service-order-bound-plan.json","survey/service_order_bound.py","screen_service_orders.py",
              "survey/service-order-screen.json","service-order-screen.zip",
              "finish_public_routes.py","necessary-order-plan.json","survey/necessary_order.py","order_direction_teacher.py",
              "survey/order-direction-teacher.json","order-direction-teacher.zip","necessary-order-hold/manifest.json",
              "necessary-order-hold/separation.json","necessary-order-hold/block-1.jsonl","necessary-order-hold/block-2.jsonl",
              "extra-map-separation-necessary-order.json","necessary-order-selection-trips.zip",
              "terminal-confirmation/necessary-order/selection.json","terminal-confirmation/necessary-order/decision.json",
              "terminal-confirmation/necessary-order/independent-replay.json",
              "individual-order-plan.json","individual_order_screen.py","survey/individual-order.json","individual-order.zip",
              "finish_service_order.py","composition-plan.json","composition_entry.py","composition_trials.py","composition_banks.py",
              "composition-hold/manifest.json","composition-hold/block-1.jsonl","composition-hold/block-2.jsonl",
              "composition-hold/concurrent-separation.json","extra-map-separation-composition.json","composition-registration.json",
              "composition-api.json","composition-decision.json","composition-physical-trips.zip",
              "audit_concurrent_banks.py","replicate_composition.py","composition-transfer-plan.json",
              "wave88-candidates.json","wave88-decision.json","extra-map-separation-composition-transfer.json",
              "transfer-banks-88/manifest.json","transfer-banks-88/concurrent-separation.json",
              "transfer-banks-88/block-1.jsonl","transfer-banks-88/block-2.jsonl",
              "transfer-banks-88/block-3.jsonl","transfer-banks-88/block-4.jsonl",
              "composition-transfer-audit.json","composition-transfer-trips.zip",
              "seal_composition.py","late_reflections.py","late-reflection-sample.json","late-reflection-pilot.zip",
              "survey/late-reflection-pilot.json","finish_late_reflections.py",
              "finish_composition.py","survey/exit_frontiers.cpp","survey/exit_frontiers.dll","survey/build_exit_frontiers.cmd",
              "survey/exit_frontier_policy.py","frontier_component_pilot.py","exit-frontier-pilot.zip","survey/exit-frontier-pilot.json",
              "survey/frontier_return_policy.py","exit-frontier-plan.json","exit-frontier-hold/manifest.json",
              "exit-frontier-hold/block-1.jsonl","exit-frontier-hold/block-2.jsonl","exit-frontier-hold/concurrent-separation.json",
              "extra-map-separation-exit-frontier.json","terminal-confirmation/exit-frontier/selection.json",
              "terminal-confirmation/exit-frontier/decision.json","terminal-confirmation/exit-frontier/independent-replay.json",
              "exit-frontier-selection-trips.zip",
              "terminal_credit.py","audit_credit_api.py","survey/credit_tail.cpp","survey/build_credit_tail.cmd",
              "survey/credit_tail.dll","survey/terminal-credit.json","survey/terminal-credit-original-api.json","terminal-credit.zip",
              "fit_credit_return.py","credit-return-plan.json","survey/credit_policy.py","survey/credit-return-fit.json",
              "survey/credit-return-weights.npz","extra-map-separation-credit-return.json","credit-return-hold/concurrent-separation.json",
              "credit-return-hold/manifest.json","credit-return-hold/block-1.jsonl","credit-return-hold/block-2.jsonl",
              "terminal-confirmation/credit-return/selection.json","terminal-confirmation/credit-return/decision.json",
              "terminal-confirmation/credit-return/independent-replay.json","credit-return-selection-trips.zip",
              "discount_clock.py","discount-clock-plan.json","survey/discount-clock.json","discount-clock.zip",
              "finish_objective_trials.py","survey/combined_action.py","combined_return_data.py",
              "archived_prefix_trials.py","survey/archived_prefix.py","survey/archived-prefix-400.json",
              "archived-prefix-400.zip","survey/archived-prefix-1600.json","archived-prefix-1600.zip",
              "replicate_objective.py","credit-return-transfer-plan.json","transfer-banks-90/manifest.json",
              "transfer-banks-90/block-1.jsonl","transfer-banks-90/block-2.jsonl","transfer-banks-90/block-3.jsonl",
              "transfer-banks-90/block-4.jsonl","transfer-banks-90/concurrent-separation.json","extra-map-separation-credit-return-transfer.json",
              "wave90-candidates.json","wave90-decision.json","wave90-transfer-audit.json","transfer-runs-90.zip",
              "combined-credit-plan.json","survey/combined_credit_policy.py","fit_combined_credit.py","combined_credit_ablation.py",
              "survey/combined-credit-weights.npz","survey/combined-credit-fit.json","survey/combined-credit-ablation.json","combined-credit-ablation.zip",
              "combined-credit-hold/manifest.json","combined-credit-hold/block-1.jsonl","combined-credit-hold/block-2.jsonl",
              "combined-credit-hold/concurrent-separation.json","extra-map-separation-combined-credit.json",
              "combined-credit-selection-trips.zip","terminal-confirmation/combined-credit/selection.json",
              "terminal-confirmation/combined-credit/decision.json","terminal-confirmation/combined-credit/independent-replay.json",
              "survey/combined-return-data.json","combined-return-physical.zip",
              "terminal-confirmation/fuel-repair-bridge/decision.json","terminal-confirmation/fuel-repair-bridge/independent-replay.json",
              "landmark_first_trips.py","landmark-trip-plan.json","survey/landmark-first-trips.json","landmark-first-trips.zip",
              "closed-branch-plan.json","closed_branch_pilot.py","survey/closed_branch.cpp","survey/closed_branch.dll","survey/build_closed_branch.cmd",
              "closed-branch-training.zip","survey/closed-branch-audit.json",
              "resource-pocket-plan.json","resource_pocket_trials.py","survey/resource_pockets.cpp","survey/resource_pockets.dll","survey/build_resource_pockets.cmd",
              "resource-pocket-scan.zip","resource-pocket-trips.zip","survey/resource-pocket-scan.json","survey/resource-pocket-trips.json",
              "audit_closed_branches.py","survey/closed-branch-small.json","pocket-policy-plan.json","survey/pocket_policy.py",
              "pocket-policy-hold/manifest.json","pocket-policy-hold/block-1.jsonl","pocket-policy-hold/block-2.jsonl","pocket-policy-hold/separation.json",
              "pocket-policy-selection-trips.zip","terminal-confirmation/pocket-policy/selection.json","terminal-confirmation/pocket-policy/decision.json","terminal-confirmation/pocket-policy/independent-replay.json",
              "density-physics-menu.json","density_causal_check.py","survey/density_policy.py","survey/density-causal-audit.json",
              "density-causal-estimates.zip","density-worlds-training-labels.zip","density-worlds-selection-trips.zip",
              "density-worlds-hold/manifest.json","density-worlds-hold/block-1.jsonl","density-worlds-hold/block-2.jsonl","density-worlds-hold/separation.json",
              "terminal-confirmation/density-worlds/selection.json","terminal-confirmation/density-worlds/decision.json","terminal-confirmation/density-worlds/independent-replay.json",
              "sequential-returns-plan.json","sequential_returns.py","survey/sequential-returns-800.json","survey/sequential-returns-1600.json",
              "sequential-returns-800.zip","sequential-returns-1600.zip",
              "sequential-physics-menu.json","fit_sequential_returns.py","survey/sequential_policy.py","survey/sequential-returns-fit.json","survey/sequential-heads.npz","sequential-returns-selection-trips.zip",
              "sequential-returns-hold/manifest.json","sequential-returns-hold/block-1.jsonl","sequential-returns-hold/block-2.jsonl","sequential-returns-hold/separation.json",
              "terminal-confirmation/sequential-returns/selection.json","terminal-confirmation/sequential-returns/decision.json","terminal-confirmation/sequential-returns/independent-replay.json",
              "belief-rollout-transfer-plan.json","transfer-banks-70/manifest.json","transfer-banks-70/block-1.jsonl",
              "transfer-banks-70/block-2.jsonl","transfer-banks-70/block-3.jsonl","transfer-banks-70/block-4.jsonl",
              "early-probe-training-labels.zip","early-probe-selection-trips.zip","early-probe-hold/manifest.json","early-probe-hold/separation.json",
              "early-probe-hold/block-1.jsonl","early-probe-hold/block-2.jsonl","terminal-confirmation/early-probe/selection.json",
              "terminal-confirmation/early-probe/decision.json","terminal-confirmation/early-probe/independent-replay.json",
              "paired_probe_returns.py","survey/paired-probe-returns-audit.json","paired-probe-returns.zip",
              "audit_concurrent_maps.py","concurrent-map-separation.json",
              "audit_selected_trips.py","terminal-confirmation/mixed-budget/independent-replay.json",
              "terminal-confirmation/observable-lookahead/independent-replay.json","terminal-confirmation/capacity-causal/independent-replay.json",
              "capacity-causal-plan.json","survey/capacity_causal.py","capacity_causal_data.py","fit_capacity_causal.py",
              "audit_capacity_causal.py","survey/capacity-causal-fit.json","survey/capacity-causal-weights.npz",
              "survey/capacity-causal-audit.json","capacity-causal-training-trips.zip","capacity-causal-selection-trips.zip",
              "capacity-causal-hold/manifest.json","capacity-causal-hold/separation.json","capacity-causal-hold/block-1.jsonl",
              "capacity-causal-hold/block-2.jsonl","terminal-confirmation/capacity-causal/selection.json","terminal-confirmation/capacity-causal/decision.json",
              "contact-transfer-plan.json","replicate_contact.py","wave53-candidates.json","wave53-decision.json",
              "transfer-runs-53.zip","wave53-transfer-replay.json","audit_contact_transfer.py",
              "survey/landmark_router.py","survey/router_trips.py","survey/fit_landmark_router.py",
              "survey/landmark-router-trees.json","audit_router.py","landmark-router-training-trips.zip","survey/router-audit.json",
              "survey/twin-original.pt","survey/twin-augmented.pt","transfer-runs-36.zip",
              "second-leg-plan.json","survey/second_leg.py","survey/second_leg_data.py","survey/fit_second_leg.py",
              "audit_second_leg.py","second-leg-demonstrations-600.zip","second-leg-demonstrations-2400.zip",
              "survey/second-leg-audit-600.json","survey/second-leg-audit-2400.json","survey/second-leg.pt","survey/second-leg-fit.json",
              "survey/recovery-fit.json","survey/recovery-student.pt","recovery-demonstrations-600.zip",
              "survey/recovery-audit-600.json","recovery-demonstrations-2400.zip","survey/recovery-audit-2400.json",
              "survey/early_physical_policy.py","survey/fit_early_physical.py","survey/early-physical-fit.json",
              "survey/early-physical-weights.npz"):
        if (HERE/n).is_file():files.append(n)
    for family in ("orientation","rotor-return","passage","initial-scenario","lattice","decision-tree","early-physical","automaton-tutor","resource-sensitivity","recovery","twin-student","second-leg","landmark-router","fuel-gradient","walk-grammar","budget-risk","exit-distribution"):
        for suffix in ("-selection-trips.zip","-training-labels.zip"):
            if (HERE/(family+suffix)).exists():files.append(family+suffix)
    for name in ("loss-frontier-training.zip","full-atlas-training.zip","landmark-training-and-confirmation.zip","probe-paired-runs.zip",
                 "arrival-paired-runs.zip","opening-paired-runs.zip","origin-paired-runs.zip",
                 "survey/rotor.pt","survey/rotor-fit.json","survey/rotor-navigation.json","wave12-decision.json","wave13-decision.json"):
        if (HERE/name).is_file():files.append(name)
    for name in ("group","frontier","navigator","descent","atlas","rotor","orientation","rotor-return","passage","initial-scenario","lattice","decision-tree","early-physical","automaton-tutor","resource-sensitivity","recovery","twin-student","second-leg","landmark-router","fuel-gradient","walk-grammar","budget-risk","exit-distribution","first-refuel"):
        for item in ("selection.json","decision.json"):
            target=HERE/"terminal-confirmation"/name/item
            if target.is_file():files.append(target.relative_to(HERE).as_posix())
    for family in ("first","combined"):
        folder=HERE/"first-central"/family
        if (folder/"decision.json").is_file():
            files.extend(p.relative_to(HERE).as_posix() for p in sorted(folder.glob("*.json*")))
    files.extend(f"fresh-seven-runs/wave4-0/block-{i}.jsonl" for i in range(1, 5))
    files.extend(p.relative_to(HERE).as_posix() for p in sorted((HERE/"architecture").glob("*.svg")))
    files.extend(["pause.md", "review-fixes.md", "stage_wave4.py", "verify-wave4/review.py",
                  "wave9_journals.py", "replay_wave9_journals.py", "wave9-journal-replay.json",
                  "combined_credit_confirmation.py", "test_combined_credit_confirmation.py",
                  "test_wave9_journals.py", "verify-wave4/test_review.py"])
    confirmation = HERE / "terminal-confirmation/combined-credit"
    register = confirmation / "verified-v2/registration.json"
    receipt_path = confirmation / "verified-v2/verified-replay.json"
    registration = json.loads(register.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["registration"] != digest(register) or receipt["pairs"].keys() != registration["legacy_inputs"].keys():
        raise ValueError("The combined-credit replay receipt differs from the frozen inventory")
    inputs = {HERE / name: sha for name, sha in registration["local"].items()}
    inputs[confirmation / "selection.json"] = registration["selection"]
    for name, arms in registration["legacy_inputs"].items():
        for arm, sha in arms.items():
            inputs[confirmation / f"{name}.{arm}.json"] = sha
        inputs[confirmation / "verified-v2/pairs" / f"{name}.json"] = receipt["pairs"][name]
    for path, expected in inputs.items():
        if not path.resolve().is_relative_to(HERE) or digest(path) != expected:
            raise ValueError(f"Registered combined-credit input differs: {path}")
        files.append(path.relative_to(HERE).as_posix())
    files.extend(path.relative_to(HERE).as_posix() for path in (register, receipt_path))
    files.extend(path.relative_to(HERE).as_posix() for path in sorted(confirmation.glob("verified-v2/pairs/*.json")))
    for name in ("wave6-candidates.json","wave7-candidates.json","wave6-decision.json","wave7-decision.json",
                 "wave9-decision.json","wave11-decision.json","wave12-decision.json","wave13-decision.json","wave14-decision.json",
                 "survey/late-sequences.json","survey/late-physical-audit.json","late-physical-routes.zip","landmark-frozen.json","survey/known-return-profile.json",
                 "landmark-confirmation/decision.json","survey/loss-frontier-fit.json","survey/loss-frontier.pt"):
        if (HERE/name).is_file():files.append(name)
    for method,model in [("physical-switch","physical-switch"),("field-fit","route-fields")]:
        if (survey/(method+".json")).is_file():
            files.extend("survey/"+n for n in [method+".json",model+".pt"])
    for root in ("development-new","development-seven","development-eleven","development-twelve","development-thirteen","development-fourteen","rotor-return-hold","passage-hold","initial-scenario-hold","lattice-hold","decision-tree-hold","early-physical-hold","automaton-tutor-hold","resource-sensitivity-hold","recovery-hold","twin-student-hold","second-leg-hold","landmark-router-hold","fuel-gradient-hold","walk-grammar-hold","budget-risk-hold","exit-distribution-hold","first-refuel-hold","transfer-banks-36","transfer-banks-53"):
        if (HERE/root/"manifest.json").is_file():
            files.extend(p.relative_to(HERE).as_posix() for p in sorted((HERE/root).glob("*.json*")))
    archives = {}
    for folder,count,name in [("wave4-demonstrations",2000,"clone-training"),
                              ("cloned-continuations",180,"cloned-returns"),("group-returns",160,"sibling-returns")]:
        target = HERE / (name+".zip")
        src = target if target.exists() else work / target.name
        archive(survey/folder,count,src)
        if src != target:
            jobs[target] = src
        archives[target.name] = src
        files.append(name+".zip")
    for name in dict.fromkeys(files):
        src=archives.get(name, HERE/name)
        if name in ("early-experiments.md","progress.md","pause.md") or name.startswith("architecture/"):
            rendered=work/("published-"+src.name)
            rendered.write_bytes(document_bytes(src, DIP/name))
            src=rendered
        jobs[DIP/name] = src
    curriculum="curriculum/hard-terminal/report.md"
    src=HERE.parent/"diplom-rl90-curriculum/hard-terminal/report.md"
    jobs[HERE/curriculum] = jobs[DIP/curriculum] = src
    files.append(curriculum)
    for folder,names in (("resource",("excluded-before-budget.txt","geometry_exclusions.py")),
                         ("recovery",("brief.json","README.md","reports/round-1-00026-ec30270904fe.md",
                                      "recovery-evidence/receipts.json","recovery-evidence/submission.json")),
                         ("topology",("brief.json","README.md","reports/round-1-00014-6a6fbfe32e74.md","simultaneous-ranges/receipts.json","simultaneous-ranges/submission.json")),
                         ("public-routes",("brief.json","README.md","reports/round-1-00012-1793e03e22d4.md",
                                          "route-evidence/receipts.json","route-evidence/submission-compact.json","route-evidence/measurements.zip")),
                         ("order-identification",("brief.json","README.md","reports/round-1-00007-142ce827b6eb.md",
                                          "order-evidence/receipts.json","order-evidence/submission.json","order-evidence/measurements.zip")),
                         ("policy-composition",("brief.json","README.md","reports/round-1-00016-e21953c3e32f.md",
                               "compose-primary/receipts.json","compose-primary/submission.json","compose-primary/measurements.zip")),
                         ("terminal-credit",("brief.json","README.md","reports/round-1-00015-b2f163730d66.md",
                               "deployed-return/submission.json","deployed-return/receipts.json","deployed-return/measurements.zip")),
                         ("late-orientation",("brief.json","README.md","reports/round-1-00006-1c2b73fd13f7.md",
                              "late-reflections/submission.json","late-reflections/receipts.json","late-reflections/summary.json","late-reflections/physical.zip")),
                         ("frontier-components",("brief.json","README.md","reports/round-1-00012-22564bf2084a.md",
                               "exit-side/receipts.json","exit-side/submission.json","exit-side/measurements.zip")),
                         ("combined-returns",("brief.json",)),
                         ("legacy-options",("brief.json",)),("slope-composition",("brief.json",)),
                         ("relabel-descent",("brief.json",)),("witness-pairs",("brief.json",)),
                         ("mandatory-descent",("reports/round-1-00015-ab3a87c605ce.md",)),
                         ("episode-search",("reports/round-1-00016-273a9c5a9e84.md",)),
                         ("witness-exit",("reports/round-1-00013-24b5411e699c.md",)),
                         ("sequential",("brief.json","README.md","reports/round-1-00015-0d507fa67fb3.md","terminal-trees/receipts.json","terminal-trees/submission.json"))):
        project=HERE.parent/("diplom-rl90-"+folder)
        for name in names:
            src=project/name
            if not src.is_file():continue
            if folder in ("recovery","topology","sequential","public-routes","order-identification","late-orientation","frontier-components","policy-composition","terminal-credit") and name=="README.md":
                rendered=work/(folder+"-readme.md")
                rendered.write_bytes(src.read_bytes().replace(b"../diplom-rl90/",b"../"))
                src=rendered
            dest=("joint-topology" if folder=="topology" else folder)+"/"+name
            jobs[DIP/dest] = src
            files.append(dest)
    # Keep the compact official results available in the laboratory next to its report.
    for name in ("fit-used-bank.json","fit-report.json"):
        src=DIP/"transfer/first-choice"/name
        jobs[HERE/"transfer/first-choice"/name] = src
    for run in ("wave1-control","wave4-control"):
        for name in ("summary.json","episodes.json"):
            src=DIP/run/name
            jobs[HERE/run/name] = src
    changed = install_plan(jobs, commit=commit, check=check)
    if check:
        print(f"Checked {len(jobs)} targets; {changed} would be updated")
        return
    if commit:
        paths=sorted({(DIP/name).relative_to(ROOT).as_posix() for name in files})
        listfile=work/"published-training-paths.txt"
        listfile.write_bytes(("\n".join(paths)+"\n").encode())
        selected="--pathspec-from-file="+str(listfile)
        git=["git","-C",str(ROOT)]
        subprocess.run(git+["add","--force",selected],check=True)
        staged=set(subprocess.check_output(git+["diff","--cached","--name-only","-z"]).decode().split("\0"))
        if staged.intersection(paths):
            subprocess.run(git+["commit","--only","-m","Archive frozen training choices, paired physical returns and independent development banks",selected],check=True)
    print(f"Verified {len(files)} experiment files",flush=True)


def main(commit=False, check=False):
    with TemporaryDirectory() as directory:
        publish(commit, check, Path(directory))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--commit",action="store_true",help="Publish and commit only the selected files")
    mode.add_argument("--check",action="store_true",help="Check all destinations and report pending changes without installing files")
    args=parser.parse_args()
    main(commit=args.commit, check=args.check)
