"""Supplementary CW02a/b checks requested by reviewer F; no policy rollouts here."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import hashlib
import json
from time import perf_counter
from unittest.mock import patch

from base86 import BlindView, MOVES, RUNS, collection, output, save, snapshots
from world86 import Graph, MODES, Scene, matched, optimal, proposals


def sets_of_actions(masks):
    union = 0
    intersection = 255
    for m in masks:
        union |= m
        intersection &= m
    return (union, intersection) if masks else (None, None)


def audit_flow(out):
    stats = Counter()
    by_family = defaultdict(Counter)
    ambiguous_maps = set()
    history_maps = set()
    maps = set()
    began = perf_counter()
    with (RUNS/"CW02/queries.jsonl").open(encoding="utf-8") as records, gzip.open(
            out/"proposals.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as tape:
        for record in map(json.loads, records):
            obs = record["observation"]
            q = Scene(obs)
            expected = record["result"]["modes"]
            accepted = {mode: set() for mode in MODES}
            sets = {mode: set() for mode in MODES}
            empty_count = Counter()
            ids = {}
            boards = []
            seq = []
            for group in proposals(q, record["budget"], False):
                node = []
                for free in group:
                    if free not in ids:
                        ids[free] = len(boards)
                        cells = q.board(free)
                        digest = hashlib.sha256("\n".join(cells).encode("ascii")).hexdigest()
                        graph = Graph(q, free)
                        reads = graph.sensors()
                        mask = optimal(graph.first_costs(record["address"]))
                        filters = [matched(m, [a == b for a,b in zip(reads, q.readings)]) for m in MODES]
                        boards.append([digest, reads, mask, filters])
                        for mode, ok in zip(MODES, filters):
                            if ok:
                                accepted[mode].add(free)
                                if mask:
                                    sets[mode].add(mask)
                                else:
                                    empty_count[mode] += 1
                    node.append(ids[free])
                seq.append(node)
            for mode in MODES:
                summary = expected[mode]
                if (len(accepted[mode]) != summary["accepted"] or sorted(sets[mode]) != summary["distinct_sets"]
                        or empty_count[mode] != summary["unreachable_or_at_address"]):
                    raise AssertionError((record["name"], mode))
            marker = {"name":record["name"], "prefix":record["prefix"], "address":record["address"],
                      "mode_order": MODES, "node_order_low_high_guess": seq, "boards_sha_readings_mask_filters": boards}
            tape.write(json.dumps(marker,separators=(",",":"))+"\n")
            stats["queries"] += 1
            stats["boards"] += len(boards)
            stats["proposals_including_repeats"] += 3*len(seq)
            f = by_family[record["family"]]
            f["queries"] += 1
            maps.add(record["name"])
            for mode in MODES:
                stats[mode+"."+expected[mode]["kind"]] += 1
                stats[mode+".no_compatible_board"] += not accepted[mode]
                stats[mode+".accepted_board_at_address" if record["at_address"] else mode+".accepted_board_unreachable"] += empty_count[mode]
            both = expected["both"]
            f[both["kind"]] += 1
            if both["pair"]:
                ambiguous_maps.add(record["name"])
                if all(item["same"] for item in record["same_history_both"]):
                    history_maps.add(record["name"])
                    stats["certified_history."+both["kind"]] += 1
            for other in ("F", "R"):
                key = "both_vs_"+other
                changed = sets["both"] != sets[other]
                stats[key+".drops_any_board"] += len(accepted["both"]) < len(accepted[other])
                stats[key+".drops_any_attainable_mask"] += changed
                stats[key+".both_retain_reachable_target"] += bool(sets["both"]) and bool(sets[other])
                if sets["both"] and sets[other]:
                    u0, i0 = sets_of_actions(sets[other])
                    u1, i1 = sets_of_actions(sets["both"])
                    stats[key+".changes_union_with_support"] += u0 != u1
                    stats[key+".changes_intersection_with_support"] += i0 != i1
                stats[key+".removes_all_supported_masks"] += bool(sets[other]) and not sets["both"]
    save(out/"result.json", {"seconds":perf_counter()-began,"stats":dict(stats),"families":by_family,
                             "maps":len(maps),"maps_any_pair":len(ambiguous_maps),
                             "maps_any_same_history_pair":len(history_maps)})


def as_view(obs):
    prev = next((m for m in MOVES if list(m.value) == obs["last_move"]), None)
    return BlindView(tuple(obs["memory"]), tuple(obs["window"]), tuple(obs["position"]), obs["dx"], obs["dy"],
                     obs["fuel_distance"], obs["repair_distance"], prev, obs["moved"])


def isolation(out):
    import numpy as np
    import torch
    import actor86
    torch.manual_seed(86003)
    torch.set_num_threads(1)
    model = actor86.Head().eval()
    train, index, split = collection()
    budget = json.loads((RUNS/"CW01/result.json").read_bytes())["budget"]
    report = []
    def capture(view):
        actor = actor86.Actor("none", budget)
        path = []
        choose = actor.routes.encode
        solve = actor86.search
        def routes(prior_view):
            vals = choose(prior_view)
            a, k = np.unravel_index(vals[1].argmax(), vals[1].shape)
            site_index = int(vals[2][a,k])
            w = len(prior_view.memory[0])
            x, y = prior_view.position
            sites = actor.routes.geometry(prior_view.memory,(y+prior_view.dy)*w+x+prior_view.dx)[2]
            site = int(sites[site_index])
            path.append(("route", prior_view.fuel_distance, prior_view.repair_distance, site, int(a)))
            return vals
        def track(scene, address, nodes, modes):
            found = solve(scene,address,nodes,modes)
            path.append(("search",scene.seed,scene.readings,address,nodes,modes,found))
            return found
        actor.routes.encode = routes
        with patch.object(actor86, "search", track):
            x,p = actor.inputs(view)
        with torch.no_grad():
            logits = model(torch.from_numpy(x), torch.from_numpy(p)).numpy()
        actor.routes.encode = choose
        actor.clear()
        return x, p, logits, path
    for i in split["tune"]:
        obs, _, _ = next(snapshots(train[i],index[i]))
        view = as_view(obs)
        base = capture(view)
        for f, r in [(None,None),(0,0),(7,19)]:
            other = capture(replace(view,fuel_distance=f,repair_distance=r))
            if not all(np.array_equal(a,b) for a,b in zip(base[:3],other[:3])) or base[3] != other[3]:
                raise AssertionError("control depends on sensor values")
        report.append({"name":train[i]["name"],"original":[view.fuel_distance,view.repair_distance],
                       "address_index":base[3][0][3],"starting_action":int(base[2].argmax()),
                       "entered_search":len(base[3])>1,"perturbations":3})
    save(out/"result.json", {"inputs_identical":True,"maps":report,"comparisons":3*len(report)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag",choices=("CW02a","CW02b"))
    args=parser.parse_args()
    out=output(args.tag)
    try:
        (audit_flow if args.tag == "CW02a" else isolation)(out)
    except Exception as exc:
        save(out/"failure.json", {"error":repr(exc)})
        raise
