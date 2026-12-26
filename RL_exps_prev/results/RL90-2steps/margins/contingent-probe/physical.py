import collections
import json
from temperature_controller import HERE, MODES, common, np, parent, scores_with, second_values

FOLDER = HERE / "physical"


def note(sample, step, view, prev, stats, examples):
    (mask, _, info), old, grouped = sample
    legal = np.flatnonzero(mask)
    table = .62 * grouped[0] + .38 * grouped[1]
    original = .62 * old[0, :, 3] + .38 * old[1, :, 3]
    for a in legal:
        weak, full, oracle, weak_groups, full_groups, delta, delta_groups = table[a]
        assert weak <= full + 1e-8 and full <= oracle + 1e-8
        stats["first_action_values"] += 1
        stats["window_gain_sum"] += full - weak
        stats["oracle_gap_sum"] += oracle - full
        stats["old_minus_full_sum"] += original[a] - full
        stats["window_improves"] += int(full - weak > 1e-8)
        stats["per_world_optimistic"] += int(oracle - full > 1e-8)
        stats["legacy_above_full"] += int(original[a] - full > 1e-8)
        stats["legacy_below_full"] += int(full - original[a] > 1e-8)
        for label, difference in (("window", full - weak), ("optimism", oracle - full),
                                  ("old_above", original[a] - full), ("old_below", full - original[a])):
            if difference > examples.get(label, {}).get("difference", 1e-8):
                examples[label] = dict(difference=difference, step=step, action=int(a),
                    position=view.position, distances=[view.fuel_distance, view.repair_distance],
                    previous=prev, window=view.window, stocks=[view.fuel,view.health],
                    values=[weak, full, oracle, original[a], delta],
                    groups=[weak_groups, full_groups, delta_groups], best_sensor_error=info[1])


def run(row, control):
    cache, trips, examples = {}, {}, {}
    stats = collections.Counter()
    for mode in MODES:
        env = common.env_for(row)
        previous = (None, None)
        actions, changes = [], []
        first = None
        while env.status is common.Status.RUNNING:
            view = env.view
            key = view, previous
            if key not in cache:
                q = np.asarray(control.scores(view, previous)).copy()
                data = second_values(view, previous)
                if data is not None:
                    stats["views"] += 1
                    if stats["views"] == 1:
                        original = parent.prepare(view, previous, "probePlanRisk")
                        for actual, expected in zip([*data[0], data[1]], [*original[0], original[1]]):
                            assert np.array_equal(actual, expected)
                        stats["upstream_equal"] += 1
                    note(data, env.steps, view, previous, stats, examples)
                votes = {m: int(scores_with(view,previous,q,data,m).argmax()) for m in MODES}
                if len(set(votes.values())) > 1:
                    if len(examples.get("votes", [])) < 6:
                        examples.setdefault("votes", []).append(dict(step=env.steps, position=view.position,
                            distances=key[1], current=[view.fuel_distance, view.repair_distance],
                            votes=votes, resources=[view.fuel,view.health]))
                cache[key] = votes
            votes = cache[key]
            move = votes[mode]
            if move != votes[mode.split("-")[0]+"-old"]:
                changes.append([env.steps, move, votes[mode.split("-")[0]+"-old"]])
            actions.append(str(move))
            previous = (view.fuel_distance, view.repair_distance)
            env.step(common.MOVES[move])
            assert env.moved
            if first is None and (env.refuels or env.repairs):
                first = [env.steps, "F" if env.refuels else "R"]
        trips[mode] = dict(outcome=env.status.name, actions="".join(actions), first=first,
                           both=bool(env.refuels and env.repairs), end=[env.position, env.fuel, env.health],
                           changes=changes)
    return dict(name=row["name"], family=row["family"], geometry=row["geometry"],
                tier=row["tier"], trips=trips, statistics=dict(stats), examples=examples)


def main(offset=56,count=48):
    FOLDER.mkdir(exist_ok=True)
    rows = common.select("original", offset, count)
    assert len({r["geometry"] for r in rows}) == len(rows)
    common.write(FOLDER / "bank.json", dict(source="E-0016/data/train.jsonl", offset=offset, modes=list(MODES),
                 ids=[[r["name"], r["geometry"]] for r in rows]))
    control = common.base()
    for i, row in enumerate(rows):
        path = FOLDER / (row["name"]+".json")
        if not path.exists():
            common.write(path, run(row, control))
        if (i + 1) % 8 == 0:
            print("Physical maps", i + 1, flush=True)
    results = [json.loads((FOLDER / (r["name"]+".json")).read_bytes()) for r in rows]
    summary = {}
    for mode in MODES:
        trips = [r["trips"][mode] for r in results]
        summary[mode] = dict(outcomes=dict(collections.Counter(t["outcome"] for t in trips)),
                             first=sum(bool(t["first"]) for t in trips), both=sum(t["both"] for t in trips))
    pairs = {}
    for family in ("plan","adapt"):
        suffixes = [m.split("-", 1)[1] for m in MODES if m.startswith(family+"-")]
        for a,b in ((a,b) for i,a in enumerate(suffixes) for b in suffixes[i+1:]):
            left,right=family+"-"+a,family+"-"+b
            cases={"rescued":[],"lost":[],"different_actions":[]}
            for r in results:
                l,h = r["trips"][left], r["trips"][right]
                if l["actions"] != h["actions"]:
                    cases["different_actions"].append(r["name"])
                if (l["outcome"]=="SUCCESS") != (h["outcome"]=="SUCCESS"):
                    cases["rescued" if h["outcome"]=="SUCCESS" else "lost"].append(r["name"])
            pairs[left+"/"+right]=cases
    total=collections.Counter()
    for r in results:
        total.update(r["statistics"])
    common.write(FOLDER/"summary.json",dict(maps=len(rows),trips=len(rows)*len(MODES),
                 actions=sum(len(t["actions"]) for r in results for t in r["trips"].values()),
                 summary=summary, pairs=pairs, statistics=dict(total)))
    print(summary,flush=True)

if __name__ == "__main__":
    main()
