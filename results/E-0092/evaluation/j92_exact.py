"""J92. Exact small-graph reference using forward enumeration of path prefixes."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import json

ZERO = Fraction(0)
ONE = Fraction(1)


def masses(start, goal, horizon, successors, *, stop_at_goal=True, gamma=ONE):
    """successors(state) returns (move, next_state, weight); goal tests full state."""
    by_first = defaultdict(Fraction)
    if goal(start) or horizon == 0:
        return {}
    stack = [(start, None, ONE, 0)]
    while stack:
        state, first, weight, length = stack.pop()
        if length and goal(state):
            by_first[first] += weight
            if stop_at_goal:
                continue
        if length == horizon:
            continue
        for action, nxt, edge in successors(state):
            if edge:
                stack.append((nxt, action if length == 0 else first,
                              weight * edge * gamma, length + 1))
    return dict(by_first)


def conditional(values):
    total = sum(values.values(), ZERO)
    return {action: mass / total for action, mass in values.items()} if total else {}


def run_graph(edges, horizon, *, stop=True, gamma=ONE):
    return masses("s", lambda s: s == "g", horizon, lambda s: edges.get(s, ()),
                  stop_at_goal=stop, gamma=gamma)


def main():
    direct = {"s": [("direct", "g", Fraction(2, 5)), ("detour", "b", Fraction(3, 5))],
              "b": [("c", "c", ONE)], "c": [("g", "g", ONE)],
              "g": [("u", "u", ONE)], "u": [("g", "g", ONE)]}
    spur = {"s": [("spur", "d", Fraction(1, 2)), ("direct", "g", Fraction(1, 2))],
            "d": [("back", "s", ONE)]}
    trap = {**spur, "d": [("stay", "d", ONE)]}
    cases = {
        "repeat_first_H3": (run_graph(direct, 3), {"direct": Fraction(2, 5), "detour": Fraction(3, 5)}),
        "repeat_visits_H3": (run_graph(direct, 3, stop=False), {"direct": Fraction(4, 5), "detour": Fraction(3, 5)}),
        "repeat_conditional_all_visits": (conditional(run_graph(direct, 3, stop=False)), {"direct": Fraction(4, 7), "detour": Fraction(3, 7)}),
        "short_H2": (run_graph(direct, 2), {"direct": Fraction(2, 5)}),
        "spur_return_H3": (run_graph(spur, 3), {"direct": Fraction(1, 2), "spur": Fraction(1, 4)}),
        "spur_trap_H3": (run_graph(trap, 3), {"direct": Fraction(1, 2)}),
        "discount_half": (run_graph(direct, 3, gamma=Fraction(1, 2)), {"direct": Fraction(1, 5), "detour": Fraction(3, 40)}),
        "already_at_goal": (masses("g", lambda s: s == "g", 3, lambda s: direct[s]), {}),
        "unreachable": (run_graph({"s": [("loop", "s", ONE)]}, 4), {}),
        "zero_horizon": (run_graph(direct, 0), {}),
    }
    out = {}
    for name, (actual, expected) in cases.items():
        out[name] = {"values": {k: str(v) for k, v in actual.items()},
                     "expected": {k: str(v) for k, v in expected.items()}, "ok": actual == expected}
    path = Path(__file__).with_name("j92-analytic.json")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(x['ok'] for x in out.values())}/{len(out)} exact comparisons")
    return int(any(not row["ok"] for row in out.values()))


if __name__ == "__main__":
    raise SystemExit(main())

