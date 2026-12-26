"""На сохранённой поездке найти первый ход, после которого финиш уже физически невозможен."""
from collections import Counter, deque
from heapq import heappop, heappush
from pathlib import Path
import random
from statistics import median

import torch

from archive_achieved_peak import PARENT
from maze.grid import destination, wave
from maze.interface import Move
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from rollout_values import eight
from service_goal_holdout import OUT as BANK

OUT = HERE/"service-first-loss"
MOVES = tuple(Move)


class Reachability:
    def __init__(self, grid, goal, limit, period):
        self.grid = tuple(grid)
        self.goal = goal
        self.limit = limit
        self.period = period
        self.distance = {p:d for p,d,_ in wave(self.grid,[goal])}
        self.edges = {p:tuple(destination(self.grid,p,m) for m in MOVES) for p in self.distance}

    def step(self, state, a):
        p,t,f,h = state
        target = self.edges[p][a]
        tile = "." if target is None else self.grid[target[1]][target[0]]
        arrival = t+1
        return (p if target is None else target, arrival, 100 if tile=="F" else f-1,
                100 if tile=="R" else h-int(arrival%self.period==0))

    def can(self, state):
        p,t,f,h = state
        if p not in self.distance:
            return False
        queue = [(t+self.distance[p], t, p, f, h)]
        visited = {}
        while queue:
            lower,t,p,f,h = heappop(queue)
            if lower>self.limit:
                break
            if p==self.goal:
                return True
            if min(f,h)<=0 or t==self.limit:
                continue
            phase = t%self.period
            if self.distance[p]<=min(f,h*self.period-phase):
                return True
            stocks = visited.setdefault((p,phase),[])
            if any(of>=f and oh>=h for of,oh in stocks):
                continue
            stocks.append((f,h))
            for q,nt,nf,nh in {self.step((p,t,f,h),a) for a in range(8)}:
                if q==self.goal or min(nf,nh)>0:
                    heappush(queue,(nt+self.distance[q],nt,q,nf,nh))
        return False


def test_reachability():
    rng = random.Random(95002)
    checked = 0
    for _ in range(32):
        grid = [list("".join(rng.choices("..#FR",k=3))) for y in range(3)]
        grid[2][2] = "B"
        grid = tuple("".join(r) for r in grid)
        for period in (1,2):
            solver = Reachability(grid,(2,2),8,period)
            for _ in range(15):
                p = rng.choice(sorted(solver.distance))
                initial = (p,rng.randrange(9),rng.randrange(1,6),rng.randrange(1,5))
                queue = deque([initial])
                seen = {initial}
                expected = False
                while queue:
                    pos,t,f,h = queue.popleft()
                    if pos==(2,2):
                        expected = True
                        break
                    if t>=8 or min(f,h)<=0:
                        continue
                    for move in MOVES:
                        dest = destination(grid,pos,move)
                        location = pos if dest is None else dest
                        symbol = "." if dest is None else grid[location[1]][location[0]]
                        nxt = (location,t+1,100 if symbol=="F" else f-1,
                               100 if symbol=="R" else h-((t+1)%period==0))
                        if nxt not in seen:
                            seen.add(nxt)
                            queue.append(nxt)
                assert expected == solver.can(initial)
                checked += 1
    return checked


def snapshot(env):
    return env.position,env.steps,env.fuel,env.health


def analyze(net,row,ride):
    env = course.CourseRide(row)
    sim = env.env
    solver = Reachability(sim.level.grid, sim.level.goal, sim.limit, sim.health_period)
    path = [snapshot(sim)]
    for i,c in enumerate(ride["commands"],1):
        expected = solver.step(path[-1],int(c))
        assert env.step(int(c))[1] == (i==ride["steps"])
        path.append(snapshot(sim))
        assert path[-1]==expected
    assert env.record()==ride and solver.can(path[0]) and solver.can(path[-1])==bool(ride["success"])
    if ride["success"]:
        assert solver.can(path[len(path)//2])
        return dict(success=True,steps=ride["steps"])
    lo,hi = 0,len(path)-1
    while hi-lo>1:
        mid=(lo+hi)//2
        if solver.can(path[mid]):
            lo=mid
        else:
            hi=mid
    state = path[lo]
    options = [a for a in range(8) if solver.can(solver.step(state,a))]
    used = int(ride["commands"][lo])
    assert options and used not in options and solver.can(state) and not solver.can(path[hi])
    _,trial = eight(net,row,ride["commands"][:lo],{})
    assert trial["greedy"]==used and trial["rides"][used]==ride
    rescuers = [j for j,r in enumerate(trial["rides"]) if r["success"]]
    assert set(rescuers)<=set(options)
    p=state[0]
    successors=[solver.step(state,a)[0] for a in options]
    all_away=all(solver.distance[q]>solver.distance[p] for q in successors)
    best_rank=min(sorted(range(8),key=lambda j:-trial["old"][j]).index(a)+1 for a in options)
    earlier_service=any(q[0]!=r[0] and solver.grid[r[0][1]][r[0][0]] in "FR" for q,r in zip(path[:lo],path[1:lo+1]))
    return dict(success=False,steps=ride["steps"],first_impossible_after=hi,position=p,elapsed=lo,
                fuel_before=state[2],health_before=state[3],greedy=used,bump=path[hi][0]==p,
                chosen_goal_delta=solver.distance[path[hi][0]]-solver.distance[p],all_options_away=all_away,
                earlier_service=earlier_service,viable_actions=options,best_viable_rank=best_rank,
                one_action_rescues=rescuers,trials=trial)


def main():
    torch.set_num_threads(1)
    source=PARENT/"weights.pt"
    spec=dict(code=digest(Path(__file__)),bank=digest(BANK/"pairs.json"),donor=digest(source),
              greedy=digest(BANK/"baseline-result.json"),forks=digest(HERE/"rollout_values.py"),
              design="After each of the 280 train and 34 held service rides is frozen, find the earliest irreversible action in every failure under the exact native stocks, existing health clock and remaining horizon. A shortest-distance search with Pareto pruning is used only after the ride. Independently validate the clock against brute force and all archived physical transitions. At that first state replay each physical action once then the unchanged greedy policy to native termination. Record single-action rescues, collision, goal direction, prior service, and rank of best viable action. No change to learning or evaluation and no transfer of solver labels.")
    course.register(OUT/"registration.json",spec)
    checks=test_reachability()
    summaries={}
    net=Navigator().eval()
    net.load_state_dict(torch.load(source,map_location="cpu",weights_only=True)["state"])
    for split in ("probe","train"):
        for band,rows in read(BANK/(split+".json")).items():
            records=read(BANK/"baseline"/split/(band+".json"))
            counts=Counter()
            cuts=[]
            ranks=[]
            for row,ride in zip(rows,records,strict=True):
                if (HERE/"verified-target.json").exists(): return
                assert row["name"]==ride["name"]
                f=OUT/split/band/(row["task_id"]+".json")
                if not f.exists():
                    course.register(f,dict(task=row["task_id"],record=analyze(net,row,ride)))
                case=read(f)["record"]
                counts.update(maps=1,success=case["success"],failures=not case["success"])
                if case["success"]: continue
                cuts.append(case["first_impossible_after"])
                ranks.append(case["best_viable_rank"])
                counts.update(irreversible_first=cuts[-1]==1,irreversible_first_four=cuts[-1]<=4,
                              loss_before_first_service=not case["earlier_service"],bump=case["bump"],
                              viable_only_away=case["all_options_away"],greedy_closer=case["chosen_goal_delta"]<0,
                              one_action_rescue=bool(case["one_action_rescues"]),counterfactual_rides=8)
            summary=dict(counts=counts,median_irreversible_step=median(cuts) if cuts else None,
                         median_best_viable_rank=median(ranks) if ranks else None)
            summaries[split+"-"+band]=summary
            course.register(OUT/(split+"-"+band+".json"),summary)
            print(split,band,summary,flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),brute_force_states=checks,scores=summaries))


if __name__=="__main__":
    main()
