"""Полные физические серии E-0017 с покартовым сравнением с родителем."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import repeat
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E-0010/two-step"))
from top10 import MOVES, cases, check_maps, run_group
from maze.environment import Environment
from maze.service_sequence import FuelBeforeRepair, GuaranteedOrder, NetworkSurvey, SurveyOrder
from maze.gate_probe import CoveredProbe, WeightedProbe
from maze.corridor_departure import CorridorGates, DeepCorridors, LongCorridors, OutpostCorridors
from maze.essential_station import DirectEssential, EssentialStation
from maze.probe_signal import ProbeSignal
from maze.measured_corridors import DoorwayApproach, MeasuredApproach, MeasuredDeparture
from maze.corridor_forks import ForkAllowance
from maze.station_bridge import EarlyBridge, StationBridge
from maze.visible_corridors import VisibleCorridors
from maze.station_samples import AgreedSamples, StationSamples
from maze.gate_choices import GateChoices, GateReserve
from maze.frame_approach import FrameApproach
from maze.calibrated_approach import CalibratedApproach, CoupledCalibration
from maze.alternate_gates import AlternateGates, AgreedGates, GuaranteedProbe, MixedProbe, OneSpareProbe
from maze.expedition_services import OnwardServices, MeasuredOnward
from maze.threshold_approach import ThresholdApproach, NearestThreshold
from maze.threshold_roads import GuardedRoadThreshold, RoadThreshold
from maze.departure_stock import MarginGates, ProvisionedGates, ProvisionedProbe, ProvisionedSpare
from maze.mixed_corridors import ExtendedCorridors, MixedCorridors, UniformCorridors
from maze.search_reserve import (
    FinishOrder, FinishProbe, FinishSpare, JunctionOrder, JunctionProbe, JunctionSpare,
    ReservedSequence, SearchReserve,
)
from maze.gauge_probe import GaugeProbe, WeightedGaugeProbe
from maze.survey_departure import ReachableGates, SurveyWindows
from maze.two_step import TwoStepController


ROOT_AGENT = "unseen-return"
BRANCHES = {
    "survey-windows": (ROOT_AGENT, SurveyWindows),
    "reachable-gates": (ROOT_AGENT, ReachableGates),
    "guaranteed-order": (ROOT_AGENT, GuaranteedOrder),
    "fuel-before-repair": ("guaranteed-order", FuelBeforeRepair),
    "survey-order": ("guaranteed-order", SurveyOrder),
    "network-survey": ("survey-order", NetworkSurvey),
    "covered-probe": ("survey-order", CoveredProbe),
    "weighted-probe": ("covered-probe", WeightedProbe),
    "long-corridors": ("covered-probe", LongCorridors),
    "deep-corridors": ("covered-probe", DeepCorridors),
    "essential-station": ("covered-probe", EssentialStation),
    "direct-essential": ("essential-station", DirectEssential),
    "probe-signal": ("covered-probe", ProbeSignal),
    "measured-departure": ("long-corridors", MeasuredDeparture),
    "measured-approach": ("long-corridors", MeasuredApproach),
    "doorway-approach": ("long-corridors", DoorwayApproach),
    "outpost-corridors": ("long-corridors", OutpostCorridors),
    "corridor-gates": ("long-corridors", CorridorGates),
    "fork-allowance": ("long-corridors", ForkAllowance),
    "station-bridge": ("long-corridors", StationBridge),
    "early-bridge": ("station-bridge", EarlyBridge),
    "visible-corridors": ("long-corridors", VisibleCorridors),
    "station-samples": ("long-corridors", StationSamples),
    "agreed-samples": ("station-samples", AgreedSamples),
    "gate-choices": ("corridor-gates", GateChoices),
    "gate-reserve": ("gate-choices", GateReserve),
    "frame-approach": ("corridor-gates", FrameApproach),
    "calibrated-approach": ("corridor-gates", CalibratedApproach),
    "coupled-calibration": ("calibrated-approach", CoupledCalibration),
    "alternate-gates": ("corridor-gates", AlternateGates),
    "agreed-gates": ("corridor-gates", AgreedGates),
    "guaranteed-probe": ("agreed-gates", GuaranteedProbe),
    "mixed-probe": ("guaranteed-probe", MixedProbe),
    "onward-services": ("corridor-gates", OnwardServices),
    "measured-onward": ("onward-services", MeasuredOnward),
    "threshold-approach": ("corridor-gates", ThresholdApproach),
    "nearest-threshold": ("threshold-approach", NearestThreshold),
    "road-threshold": ("nearest-threshold", RoadThreshold),
    "guarded-road-threshold": ("road-threshold", GuardedRoadThreshold),
    "provisioned-gates": ("corridor-gates", ProvisionedGates),
    "margin-gates": ("corridor-gates", MarginGates),
    "provisioned-probe": ("guaranteed-probe", ProvisionedProbe),
    "mixed-corridors": ("corridor-gates", MixedCorridors),
    "uniform-corridors": ("mixed-corridors", UniformCorridors),
    "extended-corridors": ("mixed-corridors", ExtendedCorridors),
    "search-reserve": ("corridor-gates", SearchReserve),
    "reserved-sequence": ("search-reserve", ReservedSequence),
    "junction-order": ("search-reserve", JunctionOrder),
    "junction-probe": ("guaranteed-probe", JunctionProbe),
    "junction-spare": ("one-spare-probe", JunctionSpare),
    "finish-order": ("search-reserve", FinishOrder),
    "finish-probe": ("guaranteed-probe", FinishProbe),
    "one-spare-probe": ("guaranteed-probe", OneSpareProbe),
    "finish-spare": ("one-spare-probe", FinishSpare),
    "provisioned-spare": ("one-spare-probe", ProvisionedSpare),
    "gauge-probe": ("corridor-gates", GaugeProbe),
    "weighted-gauge": ("gauge-probe", WeightedGaugeProbe),
}
SETS = ("I","II","III","val")


def candidate(name):
    return TwoStepController(BRANCHES[name][1]())


def measure(names, case):
    return list(run_group(names, case, health_period=2, make_controller=candidate))


def read(name):
    if name == ROOT_AGENT:
        with (HERE.parent/"E-0010/two-step/adapted-episodes.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["agent"] == name]
    else:
        rows = [json.loads(line) for line in (HERE/f"{name}.jsonl").read_bytes().splitlines()]
    result = {(r["split"], r["map"]):r for r in rows}
    assert len(result) == len(rows) == 336
    return result


def compare(name, verify=False):
    parent = BRANCHES[name][0]
    before, after = read(parent), read(name)
    assert before.keys() == after.keys()
    groups = {k: {"gained": [], "lost": [], "failed_both": []} for k in SETS}
    wins = Counter()
    for split, level, _, _, terrain in cases():
        row = after[split,level]
        if verify:
            env = Environment(terrain)
            for d in row["actions"]:
                env.step(MOVES[int(d)])
            assert (env.status.name, env.steps, env.refuels, env.repairs) == tuple(
                row[k] for k in ("status","steps","refuels","repairs"))
        good = row["status"] == "SUCCESS"
        was_good = before[split,level]["status"] == "SUCCESS"
        wins[split] += good
        if not (was_good and good):
            key = "gained" if good else "lost" if was_good else "failed_both"
            groups[split][key].append(level)
    print(name, parent, [(wins[k], len(groups[k]["gained"]), len(groups[k]["lost"])) for k in SETS], flush=True)
    path = HERE / f"{name}-comparison.json"
    summary = dict(parent=parent, wins=dict(wins), maps=groups)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=BRANCHES)
    parser.add_argument("--workers", type=int, default=6)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true")
    checks.add_argument("--repeat", action="store_true", help="заново принять каждое решение и сверить полные поездки")
    args = parser.parse_args()
    check_maps()
    levels = list(cases())
    assert Counter(c[0] for c in levels) == {"I":100,"II":100,"III":100,"val":36}
    if args.repeat:
        saved = {name: read(name) for name in args.names}
        with ProcessPoolExecutor(args.workers) as pool:
            for case, group in zip(levels, pool.map(measure, repeat(args.names), levels), strict=True):
                assert {name for name, _ in group} == set(args.names), case[:2]
                for name, episode in group:
                    assert episode == saved[name][case[:2]], (name, case[:2])
        print(f"Повтор совпал по всем командам и исходам на {len(levels)} картах.", flush=True)
        return
    if not args.check:
        from contextlib import ExitStack
        with ExitStack() as stack, ProcessPoolExecutor(args.workers) as pool:
            done, writers = {}, {}
            for name in args.names:
                path = HERE / f"{name}.jsonl"
                data = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
                keys = {(r["split"],r["map"]) for r in data}
                assert len(keys)==len(data) and keys <= {c[:2] for c in levels}
                done[name] = keys
                writers[name] = stack.enter_context(path.open("a", encoding="utf8", newline="\n"))
            jobs = []
            for case in levels:
                missing = [n for n in args.names if case[:2] not in done[n]]
                if missing:
                    jobs.append(pool.submit(measure, missing, case))
            for i, future in enumerate(as_completed(jobs), 1):
                for name, row in future.result():
                    writers[name].write(json.dumps(row, ensure_ascii=False)+"\n")
                    writers[name].flush()
                if i%50==0:
                    print(i, "/", len(jobs), flush=True)
    for name in args.names:
        compare(name, args.check)


if __name__ == "__main__":
    main()
