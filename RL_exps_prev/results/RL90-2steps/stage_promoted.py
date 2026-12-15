"""Install a promoted, sealed policy into its dedicated Diplom branch folder."""
import argparse
import json
import subprocess

from prepare_wave3 import HERE, ROOT, DIP, digest
from stage_wave4 import install


def stage(wave):
    branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    if branch != "RL-2steps":
        raise ValueError(f"Unexpected branch {branch}")
    tag = f"wave{wave}"
    folder = HERE / tag
    target = DIP / tag
    manifest = json.loads((folder / "seal.json").read_bytes())
    for name, expected in manifest["files"].items():
        deployed = (target / name).resolve()
        assert deployed.is_relative_to(ROOT.resolve()),name
        if deployed.is_file() and digest(deployed)==expected:
            continue
        if deployed.is_relative_to(DIP):
            source = (folder / name).resolve()
            if name.startswith("../transfer/topology/primary/"):
                source = HERE.parent/"diplom-rl90-transfer/topology/freeze-joint"/deployed.name
                install(source, deployed, expected)
                continue
            if name.startswith("../transfer/topology/selected/"):
                source = HERE.parent/"diplom-rl90-transfer/topology/freeze-secondary"/deployed.name
                install(source, deployed, expected)
                continue
            if name.startswith("../transfer/first-choice/"):
                source = HERE.parent/"diplom-rl90-transfer/first-choice"/deployed.name
                install(source, deployed, expected)
                continue
            if name.startswith("../margins/arrival-margin/"):
                source=HERE.parent/"diplom-rl90-margins/arrival-margin"/deployed.name
                install(source,deployed,expected)
                continue
            if name.startswith("../origin/inverse-history/"):
                source=HERE.parent/"diplom-rl90-origin/inverse-history"/deployed.name
                install(source,deployed,expected)
                continue
            assert source.is_relative_to(HERE)
            install(source, deployed, expected)
        else:
            assert deployed.is_relative_to(ROOT) and digest(deployed) == expected, name
    for name in manifest["extra_train"]:
        deployed = (target / name).resolve()
        assert deployed.is_relative_to(ROOT.resolve()),name
        if deployed.is_relative_to(DIP):
            if deployed.is_file() and digest(deployed)==manifest["extra_train"][name]:
                continue
            source = (folder / name).resolve()
            if name.startswith("../origin/inverse-history/"):
                source=HERE.parent/"diplom-rl90-origin/inverse-history"/deployed.name
            else:
                assert source.is_relative_to(HERE)
            install(source, deployed, digest(source))
    companions = [f"{tag}/seal.json", f"{tag}-plan.json", f"{tag}-candidates.json", f"{tag}-decision.json",
                  f"choose_wave{wave}.py", f"compare_wave{min(wave,6)}.py", "register_promoted.py",
                  "final_entry.py", "stage_promoted.py"]
    if wave==8:
        companions=[f"{tag}/seal.json","topology-transfer-plan.json","topology-central/decision.json",
                    "topology_entry.py","register_topology.py","evaluate_topology.py","wave9_journals.py","stage_promoted.py"]
    if wave==9:
        companions=[f"{tag}/seal.json","wave9-plan.json","wave9-candidates.json","wave9-decision.json",
                    "first_combined.py","prepare_wave9.py","evaluate_topology.py","wave9_journals.py",
                    "replay_wave9_journals.py","wave9-journal-replay.json","development-seven/manifest.json","stage_promoted.py"]
        companions.extend(f"first-central/{family}/{label}.jsonl"
                          for family in ("first","combined") for label in ("dev","1","2","3","4"))
        companions.extend(f"fresh-seven-runs/wave4-0/block-{i}.jsonl" for i in range(1,5))
    if wave==10:
        companions=[f"{tag}/seal.json","shield-plan.json","shield-results/registration.json","shield-results/decision.json",
                    "register_shield.py","shield_trials.py","shield_entry.py","stage_promoted.py"]
    if wave==11:
        companions=[f"{tag}/seal.json","wave11-plan.json","wave11-candidates.json","wave11-decision.json",
                    "compare_probe.py","probe_entry.py","stage_promoted.py"]
    if wave==12:
        companions=[f"{tag}/seal.json","wave12-plan.json","wave12-decision.json","compare_margin.py","stage_promoted.py"]
    if wave==13:
        companions=[f"{tag}/seal.json","wave13-plan.json","wave13-candidates.json","wave13-decision.json",
                    "compare_opening.py","opening_stack_entry.py","stage_promoted.py"]
    if wave==14:
        companions=[f"{tag}/seal.json","wave14-plan.json","wave14-candidates.json","wave14-decision.json",
                    "compare_origin.py","stage_promoted.py"]
    if wave>=19:
        candidate=json.loads((HERE/f"{tag}-candidates.json").read_bytes())
        plan={32:"witness-transfer-plan.json",36:"nearest-replication-plan.json",70:"belief-rollout-transfer-plan.json"}.get(wave,"transfer-policy-plan.json")
        routine={32:"compare_witness.py",36:"replicate_nearest.py",70:"replicate_belief.py"}.get(wave,"transfer_selected.py")
        companions=[f"{tag}/seal.json",f"{tag}-candidates.json",f"{tag}-decision.json",plan,routine,
                    "stage_promoted.py","dev_receipt.py",f"transfer-banks-{wave}/manifest.json"]
        if wave not in (32,36,70):companions.extend(["selected_policy_entry.py","seal_selected.py",candidate["family"]+"-plan.json"])
        if wave==88:
            companions=[f"{tag}/seal.json",f"{tag}-candidates.json",f"{tag}-decision.json",f"{tag}/development-actions.jsonl",
                        "composition-transfer-plan.json","composition-registration.json","composition-transfer-audit.json",
                        "seal_composition.py","replicate_composition.py","dev_receipt.py","stage_promoted.py","transfer-banks-88/manifest.json"]
        if wave==90:
            companions=[f"{tag}/seal.json",f"{tag}-candidates.json",f"{tag}-decision.json",f"{tag}/development-actions.jsonl",
                        "credit-return-transfer-plan.json","credit-return-plan.json","wave90-transfer-audit.json",
                        "replicate_objective.py","seal_selected.py","dev_receipt.py","stage_promoted.py","transfer-banks-90/manifest.json"]
    for name in companions:
        install(HERE / name, DIP / name, digest(HERE / name))
    print(tag, len(manifest["files"]), digest(target / "seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wave", type=int, choices=(*range(5,15),19,20,21,25,27,29,31,32,35,36,38,40,42,44,46,48,50,52,56,58,60,62,64,66,68,70,80,88,90))
    stage(parser.parse_args().wave)
