"""Отличить достаточный запас для прямого пути от возможности вообще объехать станции."""
from collections import Counter, defaultdict, deque
from pathlib import Path

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from geodesic_risk import shortest_routes
from maze.grid import destination, wave
from maze.interface import Move
from protocol import DEV, HERE, course, digest, read
from refresh_native_inventory import OUT as WINS

OUT=HERE/"service-avoidance"


def avoiding(grid,start,goal):
    queue=deque([start])
    prev={start:None}
    while queue:
        p=queue.popleft()
        if p==goal:
            path=[]
            while p!=start:
                p,a=prev[p]
                path.append(a)
            return list(reversed(path))
        for i,move in enumerate(Move):
            n=destination(grid,p,move)
            if n is not None and n not in prev and grid[n[1]][n[0]] not in "FR":
                prev[n]=(p,i)
                queue.append(n)
    return None


def run_case(row,tape):
    grid=tuple(row["grid"])
    start,goal=(course.locate(grid,k) for k in "AB")
    start_dist={p:d for p,d,_ in wave(grid,[start])}
    goal_dist={p:d for p,d,_ in wave(grid,[goal])}
    d=goal_dist[start]
    original=shortest_routes(row)
    env=course.CourseRide(row)
    path=avoiding(grid,start,goal)
    limit=min(row["fuel"],row["health"]*env.env.health_period,env.env.limit)
    can=path is not None and len(path)<=limit
    if path is not None:
        assert len(path)>=d
        # Verify the shortest station-avoiding witness with the native terminal rule.
        for a in path:
            if env.step(a)[1]: break
        rr=env.record()
        assert bool(rr["success"])==can and rr["refuels"]==rr["repairs"]==0
    record=dict(geometric=d,feasible=row.get("feasible_length",None),stock_horizon=limit,classification=original,
                avoiding_length=len(path) if path is not None else None,can_avoid=can,
                stations_unavoidable_by_topology=path is None,enough_initial_stock_for_geometric_length=d<=limit)
    if tape is not None:
        e=course.CourseRide(row)
        used=set()
        first_off=None
        first_station=None
        off_station=False
        away_before=False
        last=start
        for j,c in enumerate(tape["commands"],1):
            assert e.step(int(c))[1]==(j==tape["steps"])
            pos=e.env.position
            if pos==last: continue
            off=start_dist[pos]+goal_dist[pos]>d
            if off and first_off is None: first_off=j
            if first_station is None and goal_dist[pos]>goal_dist[last]: away_before=True
            tile=grid[pos[1]][pos[0]]
            if tile in "FR":
                if first_station is None: first_station=j
                used.add(tile)
                off_station|=off
            last=pos
        assert e.record()==tape
        if tape["success"] and not can: assert used
        record.update(won=bool(tape["success"]),used="".join(sorted(used)),off_station=off_station,first_off=first_off,
                      first_station=first_station,away_before_first_station=away_before,
                      off_by_first_station=first_off is not None and first_station is not None and first_off<=first_station)
    return record


def main():
    inv=read(WINS/"result.json")
    spec=dict(driver=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              dev=digest(DEV),wins=digest(WINS/"result.json"),actor=digest(PARENT/"weights.pt"),
              design="For each original native map compute the shortest geometric path excluding visits to F/R while preserving diagonal rules on the unchanged grid. Drive each existing shortest avoidance witness to actual native termination, verifying whether stock suffices. Separate no topological avoidance, avoidance exceeding the resource horizon, and literal feasible avoidance. Replay the 680 own successful native training tapes, the held40 greedy trajectories and the native dev100 greedy34 archive. Record which successful trips physically visited a service outside all geometric shortest paths. Witnesses and geometric labels are diagnostic only. An off-geodesic visit is a fact on that ride; its necessity is a separate question.")
    course.register(OUT/"registration.json",spec)
    held=read(FOLDER/"probe.json")["native"]
    dev=[course.enriched(r) for r in course.assess_rows("dev")]
    groups=(("train",read(FOLDER/"train.json")["native"],{z["record"]["name"]:z["record"] for z in inv["best"].values()}),
            ("held",held,{r["name"]:r for r in read(HERE/"achieved34-profile/held34.json")}),
            ("dev",dev,{r["name"]:r for r in read(PARENT/"dev/rides.json")}))
    output={}
    all_stats={}
    for tag,rows,records in groups:
        table={}
        stats=defaultdict(Counter)
        for row in rows:
            if (HERE/"verified-target.json").exists(): return
            c=run_case(row,records.get(row["name"]))
            table[row["name"]]=c
            for key in ("all",c["classification"],"family-"+row["family"]):
                stats[key].update(maps=1,can_avoid=c["can_avoid"],topology_forces=c["stations_unavoidable_by_topology"],
                                  resource_forces=not c["can_avoid"] and not c["stations_unavoidable_by_topology"],
                                  sufficient_initial_length=c["enough_initial_stock_for_geometric_length"])
                if c.get("won"):
                    stats[key].update(wins=1,wins_with_avoidance_possible=c["can_avoid"],won_without_visit=not c["used"],
                                      won_with_off_station=c["off_station"],won_off_by_first_station=c["off_by_first_station"],
                                      won_with_away_before_first_station=c["away_before_first_station"] and c["first_station"] is not None)
        assert len(table)==len(rows)
        output[tag]=table
        all_stats[tag]=stats
        print(tag,dict(stats["all"]),"no safe shortest",dict(stats["no_safe_geodesic"]),flush=True)
    assert all_stats["dev"]["all"]["wins"]==34 and all_stats["train"]["all"]["wins"]==680
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=all_stats,maps=output))


if __name__=="__main__": main()
