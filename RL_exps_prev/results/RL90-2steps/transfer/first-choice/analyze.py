"""Независимое воспроизведение всех записанных физических действий и парная оценка вариантов."""
from collections import Counter,deque
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from trials import HERE, bank, save
from first_policy import MOVES


def reconstruct(row):
    grid=row["grid"]
    h,w=len(grid),len(grid[0])
    cells="".join(grid)
    edges={}
    def road(x,y):
        return 0<=x<w and 0<=y<h and grid[y][x]!="#"
    for p,c in enumerate(cells):
        if c=="#":
            continue
        y,x=divmod(p,w)
        edges[p]=[p+dx+dy*w if road(x+dx,y+dy) and (not dx or not dy or road(x+dx,y) and road(x,y+dy))
                  else p for dx,dy in (m.value for m in MOVES)]
    sites=[p for p,c in enumerate(cells) if c in "FB"]
    dist={p:0 for p in sites}
    todo=deque(sites)
    while todo:
        p=todo.popleft()
        for q in edges[p]:
            if q not in dist:
                dist[q]=dist[p]+1
                todo.append(q)
    return cells,w,edges,dist


def replay(row,board,r):
    if r["outcome"]=="NO_CONTACT_PATH":
        assert r["steps"]==0 and not r["teacher_viable"]
        return None
    cells,w,edges,dist=board
    p=cells.index("A")
    f,h=row["fuel"],row["health"]
    first={}
    counts=Counter()
    residual_R=None
    outcome="RUNNING"
    actions=bytes.fromhex(r["actions"])
    assert sha256(actions).hexdigest()==r["actions_sha256"] and len(actions)==r["steps"]
    for n,a in enumerate(actions,1):
        assert outcome=="RUNNING" and a<8
        old=p
        p=edges[p][a]
        f-=1
        h-=int(n%2==0)
        c=cells[p]
        if p!=old and c in "FR":
            if c=="F":
                f=100
            else:
                h=100
            if not first and c=="R":
                residual_R=f-dist[p]
            counts[c]+=1
            first.setdefault(c,dict(step=n,fuel=f,health=h))
        outcome=("SUCCESS" if c=="B" else "EMPTY" if f==0 else "BROKEN" if h==0 else
                 "LIMIT" if n==8*len(cells) else "RUNNING")
    y,x=divmod(p,w)
    assert (outcome,first,[x,y,f,h],counts["F"],counts["R"])==(
        r["outcome"],r["first"],r["terminal"],r["refuels"],r["repairs"])
    assert outcome!="RUNNING"
    return residual_R


def first(r):
    return min(r["first"],key=lambda s:r["first"][s]["step"],default="none")


def reachable_first_services(cells,edges):
    origin=cells.index("A")
    frontier=[origin]
    seen={origin}
    reachable=set()
    while frontier:
        p=frontier.pop()
        for q in edges[p]:
            if q in seen:
                continue
            seen.add(q)
            if cells[q] in "FRB":
                reachable.add(cells[q])
            else:
                frontier.append(q)
    return reachable


def won(r):
    return r["outcome"]=="SUCCESS"


def initial_fuel(row,board):
    # The full grid supplies exactly the two factual stock readings of the real start.
    cells,w,edges,_=board
    start=cells.index("A")
    dist={start:0}
    todo=deque([start])
    while todo:
        p=todo.popleft()
        for q in edges[p]:
            if q not in dist:
                dist[q]=dist[p]+1
                todo.append(q)
    fs=[i for i,c in enumerate(cells) if c=="F"]
    rs=[i for i,c in enumerate(cells) if c=="R"]
    goal=cells.index("B")
    dF=min(dist[i] for i in fs)
    dR=min(dist[i] for i in rs)
    def cheb(i,j):
        return max(abs(i%w-j%w),abs(i//w-j//w))
    after_R_lower=min(max(dR,cheb(start,r))+min(cheb(r,u) for u in [*fs,goal]) for r in rs)
    if row["fuel"]<after_R_lower:
        return "any_first_R_impossible_by_fuel"
    if row["fuel"]>=2*dR+dF:
        return "fuel_covers_R_return_via_A_then_F"
    return "cross_route_unknown"


def describe(rows,entries,candidate=None):
    fixed={r["geometry"]:r for r in rows}
    movements=0
    margin={}
    start_group={}
    for e in entries:
        row=fixed[e["geometry"]]
        assert row["name"]==e["id"] and row["tier"]==e["tier"]
        board=reconstruct(row)
        reachable=reachable_first_services(board[0],board[2])
        for intended in ("F","R"):
            forced=e["arms"][intended]
            assert (intended not in reachable)==(forced["outcome"]=="NO_CONTACT_PATH")
            assert first(forced) in (intended,"none")
        start_group[e["id"]]=initial_fuel(row,board)
        if start_group[e["id"]]=="any_first_R_impossible_by_fuel":
            assert not e["arms"]["R"]["teacher_viable"]
        for k,r in e["arms"].items():
            movements+=r["steps"]
            margin[e["id"],k]=replay(row,board,r)
    arms={k:[e["arms"][k] for e in entries] for k in entries[0]["arms"]}
    base=arms["base"]
    summary={}
    for k,batch in arms.items():
        summary[k]=dict(total=len(batch),success=sum(map(won,batch)),first=dict(Counter(map(first,batch))),
            outcomes=dict(Counter(r["outcome"] for r in batch)),
            first_then_result=dict(Counter(first(r)+"/"+r["outcome"] for r in batch)),
            true_feasible=sum(r.get("teacher_viable") is True for r in batch) if k in ("F","R") else None,
            gained=sum(not won(a) and won(b) for a,b in zip(base,batch)),
            lost=sum(won(a) and not won(b) for a,b in zip(base,batch)),
            changed=sum(r.get("changed",0) for r in batch),
            modified_episodes=sum(r.get("changed",0)>0 for r in batch),
            same_actions=sum(a.get("actions_sha256")==b.get("actions_sha256") for a,b in zip(base,batch)),
            first_transition=dict(Counter(first(a)+"/"+first(b) for a,b in zip(base,batch))),
            R_to_F_then_outcome=dict(Counter(a["outcome"]+"/"+b["outcome"] for a,b in zip(base,batch)
                    if first(a)=="R" and first(b)=="F")),
            per_tier={s:sum(e["tier"]==s and won(r) for e,r in zip(entries,batch)) for s in ("H1","H2","H3","H4")})
    rescues=[]
    harmful=[]
    groups={}
    estimates=Counter()
    for e in entries:
        b=e["arms"]["base"]
        f=e["arms"]["F"]
        group=groups.setdefault(start_group[e["id"]],Counter())
        group["maps"]+=1
        group["wave4_first_R"]+=int(first(b)=="R")
        group["wave4_success"]+=int(won(b))
        group["forced_F_success"]+=int(won(f))
        group["forced_R_success"]+=int(won(e["arms"]["R"]))
        group["forced_F_rescues_failed_wave4_first_R"]+=int(first(b)=="R" and not won(b) and won(f))
        if e.get("initial_order_estimate") is not None:
            pF,pR,_=e["initial_order_estimate"]
            recommended="F" if pF>pR else "R"
            rr=e["arms"]["R"]
            for tag,cf,cr in (("teacher_feasible",f["teacher_viable"],rr["teacher_viable"]),
                              ("frozen_continuation_success",won(f),won(rr))):
                if bool(cf)!=bool(cr):
                    actual="F" if cf else "R"
                    estimates[tag+"|"+actual+"|"+recommended]+=1
        if first(b)=="R" and not won(b) and won(f):
            rescues.append(dict(id=e["id"],base=b["outcome"],fuel_after_R=b["first"]["R"]["fuel"],
                fuel_minus_nearest_F_or_B_after_R=margin[e["id"],"base"],
                teacher_R_first_viable=e["arms"]["R"]["teacher_viable"],
                forced_R_result=e["arms"]["R"]["outcome"],
                initial_fuel_condition=start_group[e["id"]],
                candidate=e["arms"][candidate]["outcome"] if candidate else None))
        if first(b)=="R" and won(b) and not won(f):
            harmful.append(e["id"])
    return dict(n=len(entries),arms=summary,actions_replayed=movements,
        physical_episodes=sum(r["outcome"]!="NO_CONTACT_PATH" for batch in arms.values() for r in batch),
        initial_observable_groups=groups,initial_order_confusions=dict(estimates),
        all_three_outcomes=dict(Counter("/".join(e["arms"][s]["outcome"] for s in ("base","F","R")) for e in entries)),
        best_of_baseline_and_two_prefixes=sum(any(won(e["arms"][s]) for s in ("base","F","R")) for e in entries),
        baseline_R_fail=sum(first(b)=="R" and not won(b) for b in base),
        baseline_R_immediate_fuel_trap=sum(margin[e["id"],"base"] is not None and margin[e["id"],"base"]<0 for e in entries),
        F_prefix_rescues_baseline_R=rescues,F_prefix_loses_baseline_R=harmful,
        first_choice_feasibility=dict(Counter(f'{bool(e["arms"]["F"]["teacher_viable"])}/{bool(e["arms"]["R"]["teacher_viable"])}'
                                               for e in entries)),
        rescued_names=[e["id"] for e in entries if candidate and won(e["arms"][candidate]) and not won(e["arms"]["base"])],
        lost_names=[e["id"] for e in entries if candidate and not won(e["arms"][candidate]) and won(e["arms"]["base"])])


def report(full,winner):
    hold=full["hold"]
    final=hold["arms"][winner]
    original=hold["arms"]["base"]
    txt=["# Итоги физических поездок","",
         f"На отложенной учебной сотне исходная wave4 завершила {original['success']} поездок, "
         f"замороженная предсервисная поправка — {final['success']}. Число новых финишей — {final['gained']}, "
         f"утраченных — {final['lost']}. Поправка изменила действия на {final['modified_episodes']} картах.","",
         "| Набор | Штатная wave4 | Учитель до F | Учитель до R | Лучший из трёх на каждой карте | Обученный скорер |",
         "|---|---:|---:|---:|---:|---:|"]
    for key,title in [("fit","Подгонка, 192"),("pick","Отбор, 100"),("hold","Отложенная, 100")]:
        s=full[key]
        a=s["arms"]
        new=a.get(winner,{}).get("success","—")
        txt.append(f"| {title} | {a['base']['success']} | {a['F']['success']} | {a['R']['success']} | "
                   f"{s['best_of_baseline_and_two_prefixes']} | {new} |")
    txt.extend(["","После принудительного первого контакта во всех диагностических поездках действует обычная wave4.",
                "","## Неудачи после первого R","",
                "| Набор | Штатные отказы при R первым | Спасены F-префиксом | Из спасённых физически допустим и R первым | Входов wave4 в первый R с гарантированной нехваткой топлива |",
                "|---|---:|---:|---:|---:|"])
    for key in ("fit","pick","hold"):
        s=full[key]
        rescued=s["F_prefix_rescues_baseline_R"]
        txt.append(f"| {key} | {s['baseline_R_fail']} | {len(rescued)} | "
                   f"{sum(r['teacher_R_first_viable'] for r in rescued)} | {s['baseline_R_immediate_fuel_trap']} |")
    groups=hold["initial_observable_groups"]
    impossible=groups.get("any_first_R_impossible_by_fuel",{}).get("maps",0)
    safe=groups.get("fuel_covers_R_return_via_A_then_F",{}).get("maps",0)
    unclear=groups.get("cross_route_unknown",{}).get("maps",0)
    counts=hold["initial_order_confusions"]
    def classification(which):
        same=sum(counts.get(f"{which}|{s}|{s}",0) for s in "FR")
        all_rows=sum(v for k,v in counts.items() if k.startswith(which+"|"))
        return same,all_rows
    t_approx,n_approx=classification("teacher_feasible")
    t_ph,n_ph=classification("frozen_continuation_success")
    rescues=hold["F_prefix_rescues_baseline_R"]
    txt.extend(["",
        f"Число штатных отказов после первого R, которые удалось исправить на отложенных картах префиксом до F, — {len(rescues)}. "
        f"Из них {sum(r['base']=='EMPTY' for r in rescues)} завершались исчерпанием топлива. "
        f"На {sum(r['forced_R_result']=='SUCCESS' for r in rescues)} из спасённых карт другой маршрут до R "
        "с тем же штатным продолжением тоже довёл робота до финиша. "
        f"Если всегда заменять первый R на такой префикс до F, число потерянных штатных финишей составит "
        f"{len(hold['F_prefix_loses_baseline_R'])}."])
    if rescues:
        txt.extend(["","| Спасённая карта | Штатный отказ | Топливо в R | Запас над истинным кратчайшим расстоянием до F или B | Другой префикс до R |",
                    "|---|---|---:|---:|---|"])
        for r in rescues:
            txt.append(f"| {r['id']} | {r['base']} | {r['fuel_after_R']} | "
                f"{r['fuel_minus_nearest_F_or_B_after_R']} | {r['forced_R_result']} |")
    transitions=final["first_transition"]
    rescues_RF=final["R_to_F_then_outcome"].get("EMPTY/SUCCESS",0)
    txt.extend(["",f"Скорер изменил первый сервис с R на F на {transitions.get('R/F',0)} картах. "
        f"Из них переход EMPTY → SUCCESS произошёл на {rescues_RF}. "
        f"Ещё на {transitions.get('none/F',0)} картах исходная политика не доезжала до первого сервиса, "
        "а скорер довёл робота до F. В последней колонке таблицы показан результат другого физического подхода к R."])
    txt.extend(["","## Наблюдаемые признаки на отложенной сотне","",
        f"На {impossible} стартах из 100 простая геометрическая нижняя граница доказывала, что R первым исключает финиш. "
        f"На {safe} стартах хватало топлива на возврат от ближайшей R через A к F. Для {unclear} стартов обе проверки "
        "оставили длину перехода открытой.","",
        f"При доступной предсервисной поправке начальный прогноз угадал единственный выполнимый по учителю порядок "
        f"на {t_approx} из {n_approx} таких карт. Среди карт, где лишь один из двух проверенных физических "
        f"префиксов завершился финишем со штатным продолжением, совпадений было {t_ph} из {n_ph}.","",
        f"Отбор выбрал конфигурацию `{winner}`. Исходные значения, выигранные и потерянные карты, первые сервисы "
        "и границы топлива сохранены в [полной сводке](results.json)."])
    data=("\n".join(txt)+"\n").encode()
    dest=HERE/"outcomes.md"
    if dest.exists():
        assert dest.read_bytes()==data
    else:
        dest.write_bytes(data)


def main():
    freeze=json.loads((HERE/"freeze.json").read_bytes())
    winner=freeze["winner"]
    full={}
    split_bindings={}
    files={}
    seen=set()
    archive=HERE/"physical-episodes.zip"
    prior={}
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            prior={name:z.read(name) for name in z.namelist()}
    for split in ("fit","pick","hold"):
        rows=bank(split)
        cases=[(r["name"],r["grid"],r["fuel"],r["health"]) for r in rows]
        split_bindings[split]=sha256(json.dumps(cases,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
        keys={r["geometry"] for r in rows}
        assert not (seen&keys)
        seen|=keys
        batch=[]
        for row in rows:
            rel=split+"/"+row["name"]+".json"
            p=HERE/rel
            raw=p.read_bytes() if p.is_file() else prior[rel]
            files[rel]=raw
            batch.append(json.loads(raw))
        full[split]=describe(rows,batch,winner if split!="fit" else None)
    if prior:
        assert prior==files
    else:
        tmp=archive.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for rel,raw in sorted(files.items()):
                info=zipfile.ZipInfo(rel,(2026,1,1,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,raw)
        tmp.rename(archive)
    samples=HERE/"training-samples.zip"
    if not samples.exists():
        source=HERE/"samples"
        paths=sorted(source.glob("*.npz"))
        assert paths
        tmp=samples.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w") as z:
            for p in paths:
                info=zipfile.ZipInfo(p.name,(2026,1,1,0,0,0))
                z.writestr(info,p.read_bytes())
        tmp.rename(samples)
    save(HERE/"results.json",dict(winner=winner,distinct_geometries=len(seen),scenario_bindings_sha256=split_bindings,
            samples_sha256=sha256(samples.read_bytes()).hexdigest(),archive_sha256=sha256(archive.read_bytes()).hexdigest(),splits=full))
    report(full,winner)
    for split,r in full.items():
        print(split,{k:v["success"] for k,v in r["arms"].items()},
              "max",r["best_of_baseline_and_two_prefixes"],"R cases",r["baseline_R_fail"],len(r["F_prefix_rescues_baseline_R"]))


if __name__=="__main__":
    main()
