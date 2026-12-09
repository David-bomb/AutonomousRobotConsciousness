"""Подробности провала этапа из записанных команд, без новых заездов агента."""
from collections import Counter
from common import HERE, digest, event, lines, read, save
from maze.grid import destination
from maze.interface import Move
from maze.levels import Level

def decode(ride,row):
    level=Level.parse("\n".join([row["name"],f"{row['fuel']} {row['health']}",*row["grid"]]))
    pos=level.start
    visits=[]
    collision=streak=longest=same=0
    prev=None
    for action in ride["commands"]:
        nxt=destination(level.grid,pos,tuple(Move)[int(action)])
        if nxt is None:
            collision+=1
            streak+=1
            same+=int(streak>1 and action==prev)
            longest=max(longest,streak)
        else:
            streak=0
            pos=nxt
            ch=level.grid[pos[1]][pos[0]]
            if ch in "FR":
                visits.append(ch)
        prev=action
    assert collision==ride["bumps"] and (pos==level.goal)==bool(ride["success"])
    assert visits.count("F")==ride["refuels"] and visits.count("R")==ride["repairs"]
    return dict(name=ride["name"],status=ride["status"],qualified=ride["qualified"],group=row["group"],
                missed_services=[s for s in row.get("required","") if s not in visits],
                longest_wall_streak=longest,repeated_blocked_command=same,bumps=collision,
                service_order=ride["services"],commands=ride["steps"],observed_fraction=ride["coverage"])

def main():
    reg=HERE/"diagnostic-traces-registration.json"
    if not reg.exists():
        save(reg,dict(id="C95-DIAG-TRACES",scope="frozen stage and train diagnostics of failed adaptive runs",
                      seed=95002,device="CPU",code=digest(HERE/"diagnose.py"),bank=digest(HERE/"data/manifest.json")))
        event("C95-DIAG-TRACES","Регистрация разбора команд","Воспроизвести геометрию зарегистрированных команд, подсчитать столкновения, повторы у стен и пропуски станций.",reg)
    bank={r["name"]:r for split in ("train","stage") for r in lines(HERE/"data"/(split+".jsonl"))}
    for cfg in read(HERE/"matrix.json")["configs"]:
        if cfg["schedule"]!="adaptive":
            continue
        out=HERE/"runs"/cfg["id"]
        end=out/"result.json"
        detail=out/"diagnostic-traces.json"
        if not end.exists() or detail.exists():
            continue
        result=read(end)
        if result["eligible"]:
            continue
        phase=HERE/result["folder"]
        stats={}
        details={}
        for label in ("stage","diagnosis"):
            rides=lines(phase/label/"rides.jsonl")
            rows=[decode(r,bank[r["name"]]) for r in rides]
            losses=[r for r in rows if r["status"]!="SUCCESS"]
            stats[label]=dict(finished=len(rows)-len(losses),episodes=len(rows),
                              status=dict(Counter(r["status"] for r in rows)),
                              repeated_blocked_commands=sum(r["repeated_blocked_command"] for r in losses),
                              longest_wall_streak=max((r["longest_wall_streak"] for r in losses),default=0),
                              losses_with_wall_streak_at_least_10=sum(r["longest_wall_streak"]>=10 for r in losses),
                              missed_services=dict(Counter(s for r in losses for s in r["missed_services"])))
            details[label]=rows
        training=read(phase/"train-result.json")
        save(detail,dict(registration=digest(reg),summary=stats,train_nonzero=training["nonzero_fraction"],
                         train_penalty_at_cap=training["reached_cap"],traces=details))
        st=stats["stage"]
        event(cfg["id"]+"-DIAG","Разбор команд по сохранённой ленте",
              f"Серия ≥10 столкновений подряд была в {st['losses_with_wall_streak_at_least_10']} проигранных этапных поездках. Самая длинная серия при поражении — {st['longest_wall_streak']} команд.",detail)
    print("diagnostics current")

if __name__=="__main__":
    main()
