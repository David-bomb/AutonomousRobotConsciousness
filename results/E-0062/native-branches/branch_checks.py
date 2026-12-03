"""Physical decisions, native suffix agreement, and deterministic ties for CT-v2."""
import json


def choose_command(base, advice, logit):
    if logit == 0:
        return min(base, advice)
    return advice if logit > 0 else base


def check_support(episodes, forks):
    reference = {row["name"]: row for row in episodes}
    if len(reference) != len(episodes):
        raise ValueError("duplicate baseline episode")
    seen = set()
    supported = set()
    flipped = set()
    for row in forks:
        name, step, base = row["name"], row["step"], row["base"]
        key = name, json.dumps(row["observation"], sort_keys=True, separators=(",", ":"))
        if key in seen:
            raise ValueError("duplicate public observation on the same baseline")
        seen.add(key)
        episode = reference[name]
        branches = {int(cmd): branch for cmd, branch in row["branches"].items()}
        if set(branches) != {base, row["open"], row["contingent"]}:
            raise ValueError("physical branch missing or duplicated")
        for cmd, branch in branches.items():
            if not branch["moves"] or branch["moves"][0] != str(cmd) or len(branch["moves"]) != branch["steps"]:
                raise ValueError("invalid physical suffix")
        control = branches[base]
        if (control["moves"] != episode["moves"][step:] or step + control["steps"] != episode["steps"]
                or control["status"] != episode["status"] or control["success"] != episode["success"]
                or control["refuels"] + row["prefix_refuels"] != episode["refuels"]
                or control["repairs"] + row["prefix_repairs"] != episode["repairs"]):
            raise ValueError("baseline continuation disagrees with complete episode")
        if len(branches) > 1:
            supported.add(key)
        if any(branch["success"] != control["success"] for branch in branches.values()):
            flipped.add(key)
    return dict(maps=len(reference), snapshots=len(seen), supported=len(supported), flips=len(flipped),
                admitted=len(supported) >= 32 and len(flipped) >= 4)
