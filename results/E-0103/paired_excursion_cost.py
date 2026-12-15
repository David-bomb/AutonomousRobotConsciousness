"""Проверить, мешают ли потеря хода и повтор пройденных клеток двум наблюдавшимся префиксам."""
from collections import Counter
from pathlib import Path

from paired_excursion_join import OUT as JOIN, positions
from frontier_data import FOLDER
from protocol import HERE, course, digest, read
from reverse_own_traces import OPPOSITE, reversed_row
from reverse_unreached_exploration import OUT as TAPES

OUT = HERE/"paired-excursion-cost"


def simplify(edges, grid):
    fixed = []
    current = []
    cells = {edges[0][0]:0}
    for edge in edges:
        start, end, _ = edge
        assert start != end and (not current or current[-1][1] == start)
        if end in cells:
            cut = cells[end]
            for _, p, _ in current[cut:]:
                del cells[p]
            current = current[:cut]
        else:
            current.append(edge)
            cells[end] = len(current)
        if grid[end[1]][end[0]] in "FR":
            fixed.extend(current)
            current = []
            cells = {end:0}
    return fixed+current


def record(row, edges):
    env = course.CourseRide(row)
    for a,b,cmd in edges:
        assert env.env.position == a
        ended = env.step(cmd)[1]
        assert env.env.position == b
        if ended:
            break
    result = env.record()
    assert result["status"] != "RUNNING"
    return result


def main():
    closed = read(JOIN/"result.json")
    assert closed["summary"]["32"]["sharing_attempts"] == 358
    spec = dict(driver=digest(Path(__file__)), parent=digest(JOIN/"result.json"), paired=digest(TAPES/"result.json"),
                train=digest(FOLDER/"train.json"), design="On all 358 previously observed true same-index intersections, "
                "preserve the same two trial IDs, junction and two prefixes. Compare fresh physically reset native A "
                "outcomes for (a) original tape, (b) removing its stationary collisions only, (c) additionally "
                "chronologically erasing loops of observed edges separately between visits to actual service tiles. "
                "Keep order of service visits except moves that start and end at that same service. Do not query "
                "alternative cells, stocks or an oracle. Report incurred verification commands, terminal failures "
                "and unique parents beyond 771 and contemporary native students. Admit a future data comparison only "
                "for >=15 independent additional maps in >=3 families after the two changes.")
    course.register(OUT/"registration.json",spec)
    tasks = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    new_source = set(closed["greedy_contemporary"])
    best = {k:{} for k in ("raw","moved","simple")}
    counts = {k:Counter() for k in best}
    files = {}
    for tid, sha in closed["cases"].items():
        if (HERE/"verified-target.json").exists():
            return
        f = JOIN/"cases"/(tid+".json")
        assert digest(f) == sha
        old = read(f)
        if not any(old["attempts"]):
            continue
        row = tasks[tid]
        paired = TAPES/"cases"/(tid+".json")
        assert digest(paired) == old["source"]
        dest = OUT/"cases"/(tid+".json")
        if not dest.exists():
            raw = read(paired)
            rev = reversed_row(row)
            trials = []
            for n,joined in enumerate(old["attempts"]):
                if joined is None:
                    continue
                fw,bw = raw["forward"][n],raw["back"][n]
                fc,bc = positions(row,fw),positions(rev,bw)
                i,j = joined["forward_steps"],joined["back_steps"]
                assert fc[i]==bc[j]==tuple(joined["meeting"])
                left=[(fc[k],fc[k+1],int(fw["commands"][k])) for k in range(i)]
                right=[(bc[k],bc[k-1],OPPOSITE[int(bw["commands"][k-1])]) for k in range(j,0,-1) if bc[k]!=bc[k-1]]
                full=left+right
                a=record(row,full)
                assert a==joined["native"]
                moved=[edge for edge in full if edge[0]!=edge[1]]
                shorter=simplify(moved,row["grid"])
                assert shorter and len(shorter)<=len(moved)<=len(full)
                trials.append(dict(trial=n,raw=a,moved=record(row,moved),simple=record(row,shorter),
                                   proposed_lengths=[len(full),len(moved),len(shorter)]))
            course.register(dest,dict(parent=tid,trials=trials))
        files[tid]=digest(dest)
        for x in read(dest)["trials"]:
            for arm,c in counts.items():
                ride=x[arm]
                c.update(attempts=1,commands=ride["steps"],wins=ride["success"])
                c[ride["status"]]+=1
                if ride["success"]:
                    prior=best[arm].get(tid)
                    if prior is None or (ride["steps"],ride["commands"])<(prior["steps"],prior["commands"]):
                        best[arm][tid]=ride
    assert best["raw"]==closed["best"]
    union=set().union(*(set(d) for d in best.values()))-new_source
    families=Counter(tasks[t]["family"] for t in union)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),cases=files,counts=counts,best=best,
                    independent=sorted(union),families=families,training_eligible=len(union)>=15 and len(families)>=3))
    print("Physical cost of the same two prefixes", {k:(len(best[k]),dict(v)) for k,v in counts.items()},dict(families),flush=True)


if __name__=="__main__":
    main()
