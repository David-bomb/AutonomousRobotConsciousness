"""V82-MATH-1. Exact values of small policies on finite outcome tables."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations, product
import json
from pathlib import Path


@dataclass(frozen=True)
class World:
    required: str
    before: str
    after: str
    direct_finishes: bool
    weight: int = 1
    early: int | None = None


def optimum(worlds, horizon, arm, penalty=Fraction(0)):
    """First choice fixed to explore. A direct command is scored separately."""
    def key(index, world):
        if arm == "open":
            return "common"
        if arm == "public":
            return world.before
        if arm == "diagnostic":
            return index
        raise ValueError(arm)

    total = sum(w.weight for w in worlds)
    if horizon < 3:
        return sum(Fraction(w.weight * (w.early or 0), total) for w in worlds)
    keys = list(dict.fromkeys(key(i,w) for i,w in enumerate(worlds) if w.early is None))
    best = None
    for assignments in product("LR", repeat=len(keys)):
        rule = dict(zip(keys, assignments, strict=True))
        value = Fraction(0)
        for i, world in enumerate(worlds):
            outcome = world.early
            if outcome is None:
                outcome = int(rule[key(i,world)] == world.required)
            value += Fraction(world.weight * outcome, total)
        if len(set(assignments)) > 1:
            value -= penalty
        if best is None or value > best:
            best = value
    return best


def coordinates(worlds, horizon, penalty=Fraction(0)):
    direct = Fraction(sum(w.weight * w.direct_finishes for w in worlds),sum(w.weight for w in worlds))
    return (direct, *(optimum(worlds,horizon,arm,penalty) for arm in ("open","public","diagnostic")))


def verify():
    cases = {}
    for timing in ("none","before","after"):
        worlds = [World(side,side if timing == "before" else "x",side if timing == "after" else "x",i<3)
                  for i,side in enumerate("LLRR")]
        for horizon in (2,3):
            expected = (Fraction(3,4),Fraction(0),Fraction(0),Fraction(0)) if horizon==2 else (
                Fraction(3,4),Fraction(1,2),Fraction(1 if timing=="before" else Fraction(1,2)),Fraction(1))
            for order in permutations(worlds):
                assert coordinates(order,horizon)==expected
            cases[f"{timing}_H{horizon}"] = expected
        if timing=="before":
            for penalty in (Fraction(1,8),Fraction(1,4),Fraction(3,8)):
                observed = coordinates(worlds,3,penalty)
                assert observed[2] == max(Fraction(1,2),1-penalty)
                cases[f"extra_rule_cost_{penalty}"] = observed
    for terminal in (0,1):
        mass = [World("L","x","x",False,early=terminal),World("R","x","x",True)]
        observed = coordinates(mass,3)
        assert observed[1:] == (Fraction(terminal+1,2),)*3
        cases[f"early_terminal_{terminal}"] = observed
    unequal = [World("L","a","x",True,weight=1), World("L","b","x",True,weight=2),
               World("R","b","x",False,weight=1)]
    raw = coordinates(unequal,3)
    assert raw[2] == Fraction(3,4) and raw[2] != (1+Fraction(2,3))/2
    cases["unequal_groups"] = raw
    return dict(columns=["direct","open","public","diagnostic"],ordering="fixed exploratory first choice in last three columns",
                initial_weight_normalization=True,world_reorderings_per_horizon=24,
                cases={k:list(map(str,v)) for k,v in cases.items()})


if __name__ == "__main__":
    result = verify()
    with Path(__file__).with_name("V82-MATH-1.json").open("x", encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
