"""Контрфактическая проверка ресурсов по доступным учебным и этапным картам."""
from collections import Counter, defaultdict, deque
from common import HERE, SIZES, VAL_N, digest, event, lines, save
from maze.environment import Environment, Status
from maze.grid import destination, wave
from maze.interface import Move
from maze.levels import Level

def counterfactual(level, disabled="", forbidden_first=""):
    """Поиск по фронту недоминируемых запасов; фаза расхода и первый сервис входят в ключ."""
    initial=(level.start,level.fuel,level.health,0,False)
    queue=deque([initial])
    front=defaultdict(list)
    edges={}
    while queue:
        p,f,h,parity,cleared=queue.popleft()
        if p not in edges:
            edges[p]={destination(level.grid,p,m) for m in Move}
        for nxt in edges[p]:
            moved=nxt is not None
            q=nxt if moved else p
            if q==level.goal:
                return True
            stock=f-1
            health=h-parity
            symbol=level.grid[q[1]][q[0]] if moved else "."
            if forbidden_first and not cleared and symbol==forbidden_first:
                continue
            seen=cleared or bool(forbidden_first and symbol in "FR" and symbol!=forbidden_first)
            if symbol=="F" and symbol not in disabled:
                stock=100
            if symbol=="R" and symbol not in disabled:
                health=100
            if stock<=0 or health<=0:
                continue
            key=(q,1-parity,seen)
            states=front[key]
            if any(a>=stock and b>=health for a,b in states):
                continue
            states[:]=[(a,b) for a,b in states if a>stock or b>health]
            states.append((stock,health))
            queue.append((q,stock,health,1-parity,seen))
    return False

def main():
    path=HERE/"bank-resource-audit.json"
    reg=HERE/"bank-audit-registration.json"
    save(reg,dict(id="C95-BANK-AUDIT",hash_bank=digest(HERE/"data/manifest.json"),
                  source=digest(HERE/"audit_bank.py"),device="CPU",seed=95001,
                  scope="900 train + 100 stage only; qualification and resource counterfactuals"))
    event("C95-BANK-AUDIT","Регистрация сверки банка","Проверить пороги и обязательность F/R независимым поиском. Веса заморожены для этой проверки.",reg)
    rows_by_split={s:lines(HERE/"data"/(s+".jsonl")) for s in ("train","stage")}
    certificates={r["name"]:r for r in lines(HERE/"data/certificates.jsonl")}
    checks=[]
    counts=Counter()
    for split,rows in rows_by_split.items():
        for stage,n in enumerate(VAL_N if split=="stage" else [s[-1] for s in SIZES],1):
            part=[r for r in rows if r["stage"]==stage]
            assert len(part)==n
            minimum=VAL_N[stage-1] if split=="stage" else SIZES[stage-1][0]
            assert {r["group"] for r in part[:minimum]}==set(range((16,16,6,4,4,10)[stage-1]))
        for row in rows:
            if row["stage"] not in (4,5):
                continue
            title=row["name"]
            level=Level.parse("\n".join([title,f"{row['fuel']} {row['health']}",*row["grid"]]))
            env=Environment(level)
            visits=""
            for idx in certificates[title]["commands"]:
                env.step(tuple(Move)[idx])
                x,y=env.position
                symbol=level.grid[y][x]
                if env.moved and symbol in "FR" and symbol not in visits:
                    visits+=symbol
            assert env.status==Status.SUCCESS and visits==row["required"]
            outcomes={sym:counterfactual(level,disabled=sym) for sym in "FR"}
            assert all(outcomes[sym]==(sym not in visits) for sym in "FR")
            wrong=None
            if len(visits)==2:
                wrong=counterfactual(level,forbidden_first=visits[0])
                assert not wrong
            checks.append(dict(name=title,required=visits,without_F=outcomes["F"],without_R=outcomes["R"],
                               reverse_order_can_finish=wrong))
            counts[(split,row["stage"],visits)]+=1
    split_geoms=[{r["geometry"] for r in rows} for rows in rows_by_split.values()]
    assert not split_geoms[0]&split_geoms[1]
    sizes=[sum(s[min(i,len(s)-1)] for s in SIZES) for i in range(4)]
    assert sizes==[110,230,484,900]
    save(path,dict(manifest=digest(HERE/"data/manifest.json"),mixed_sizes=sizes,
         distinct_geometries=[len(g) for g in split_geoms],counts={str(k):v for k,v in counts.items()},
         counterfactuals=checks))
    event("C95-BANK-AUDIT","Сверка завершена",f"Проверены {len(checks)} ресурсных карт. Обязательность и порядок обслуживания подтверждены, минимальные наборы покрывают все группы.",path)

if __name__=="__main__":
    main()
