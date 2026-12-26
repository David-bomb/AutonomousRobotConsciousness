"""Train-only necessary resource conditions at the first action; no policy or dev/test data."""
import json
from collections import Counter, defaultdict

from audit import DIPLOM, HERE, TRAIN, DIRS, Replay, check, encode, save, sha


def first_action_info(row):
    r = Replay(row, instruments=True)
    goal = r.shortest([r.goal])
    x,y = r.xy
    window = tuple("".join(r.grid[yy][xx] if 0 <= yy < r.h and 0 <= xx < r.w else "#"
                           for xx in range(x-1,x+2)).replace("A",".") for yy in range(y-1,y+2))
    # Service locations completely specify the preloaded type memory outside the first window.
    key = sha(encode([r.w,r.h,r.xy,r.goal,r.find("F"),r.find("R"),window,r.f,r.hlt,
                      r.distances["F"][r.xy],r.distances["R"][r.xy],None,None]))
    may_win = []
    legal = []
    for i,delta in enumerate(DIRS):
        nxt = r.target(x,y,*delta)
        if nxt is not None:
            legal.append(i)
        p = nxt if nxt is not None else r.xy
        symbol = r.grid[p[1]][p[0]]
        fuel = 100 if symbol == "F" else r.f-1
        health = 100 if symbol == "R" else r.hlt
        if p == r.goal or (fuel > 0 and health > 0 and
                min(goal[p],r.distances["F"][p]) <= fuel and
                min(goal[p],r.distances["R"][p]) <= 2*health-1):
            may_win.append(i)
    return key,may_win,legal,r


def main():
    raw = (DIPLOM/TRAIN[0]).read_bytes()
    check(sha(raw.replace(b"\r\n",b"\n")) == TRAIN[1], "train digest")
    cohorts = defaultdict(list)
    stats = Counter()
    distribution = Counter()
    examples = []
    for line in raw.splitlines():
        row = json.loads(line)
        key, viable, legal, _ = first_action_info(row)
        cohorts[key].append(viable)
        distribution[str(len(set(legal)&set(viable)))] += 1
        if len(legal) > 1 and set(legal)-set(viable):
            stats["fork_with_demonstrably_losing_legal_first_move"] += 1
            if len(set(legal)&set(viable)) == 1:
                stats["multiple_legal_but_only_one_passes_checks"] += 1
                examples.append(dict(name=row["name"],geometry=row["geometry"],first_actions=viable,legal=legal))
    n = sum(map(len,cohorts.values()))
    upper = sum(max(sum(a in viable for viable in cases) for a in range(8)) for cases in cohorts.values())
    result = dict(split="E-0016 train",sha256_lf=TRAIN[1],n=n,distinct_initial_observations=len(cohorts),
                  max_cohort=max(map(len,cohorts.values())),first_action_upper=upper,
                  legal_candidates_passing_bound=distribution,stats=stats,examples=examples,
                  method="Optimistic mask: after first physical action, F or B must be reachable before fuel depletion and "
                         "R or B before health depletion. Count max action support per exact observation cohort.",
                  scope="Upper bound on this empirical uniform train bank only. Passing necessary constraints does not ensure completion.")
    save(HERE/"early-bound.json",result)
    print({k:v for k,v in result.items() if k not in ("examples","method","scope")})


if __name__ == "__main__":
    main()
