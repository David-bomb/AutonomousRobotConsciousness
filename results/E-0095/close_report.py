"""После терминального события сверить план с первичными записями и собрать отчёт."""
from collections import Counter, defaultdict
from common import DEV, HERE, JOURNAL, ROOT, SIZES, VALID, VALID_HASH, digest, event, lines, read, save
from audit_series import expected_return, main as audit
from diagnose import main as diagnose
from maze.grid import destination
from maze.interface import Move
from maze.levels import Level

def verify_rides(path,names):
    rows=lines(path)
    assert len(rows)==len(names)==100 and {r["name"] for r in rows}==names
    assert all(r["steps"]==len(r["commands"]) and set(r["commands"])<=set("01234567")
               and abs(expected_return(r)-r["actual_return"])<1e-10 for r in rows)
    return sum(r["status"]=="SUCCESS" for r in rows)

def verify_recorded_physics(traces,bank):
    """Reconstruct terminal states from recorded commands. No calls to the policy."""
    for row in traces:
        src=bank[row["name"]]
        level=Level.parse("\n".join([src["name"],f"{src['fuel']} {src['health']}",*src["grid"]]))
        point=level.start
        fuel,health=level.fuel,level.health
        limit=8*len(level.grid)*len(level.grid[0])
        bumps=refuels=repairs=0
        status="RUNNING"
        for t,code in enumerate(row["commands"],1):
            assert status=="RUNNING"
            target=destination(level.grid,point,tuple(Move)[int(code)])
            fuel-=1
            health-=int(t%2==0)
            if target is None:
                bumps+=1
            else:
                point=target
                tile=level.grid[point[1]][point[0]]
                if tile=="F":
                    fuel=100
                    refuels+=1
                elif tile=="R":
                    health=100
                    repairs+=1
            if point==level.goal:
                status="SUCCESS"
            elif fuel==0:
                status="EMPTY"
            elif health==0:
                status="BROKEN"
            elif t>=limit:
                status="LIMIT"
        assert status!="RUNNING" and (status,bumps,refuels,repairs)==(
            row["status"],row["bumps"],row["refuels"],row["repairs"])

def verify_journal():
    section=JOURNAL.read_text(encoding="utf-8").split("## Поэтапное обучение RL",1)[1].split("## Запуски новой серии",1)[0]
    actual=Counter(s for s in section.splitlines() if " | E-0095 | " in s)
    expected=Counter()
    for e in lines(HERE/"events.jsonl"):
        assert (HERE/e["artifact"]).is_file()
        line=f"| {e['run']} · {e['time'][:16]} | {e['action']} | E-0095 | {e['summary']} | [Данные](../../results/E-0095/{e['artifact']}) |"
        expected[line]+=1
    assert actual==expected, (expected-actual,actual-expected)
    return sum(actual.values())

def finish():
    terminal=read(HERE/"terminal.json")
    assert terminal["reason"] in ("threshold","exhausted")
    audit()
    diagnose()
    logged=verify_journal()
    checked=read(HERE/"coverage-audit.json")
    assert not any(d["requires_continuation"] for d in checked["promotion_discrepancies"])
    matrix=read(HERE/"matrix.json")
    assert all(digest(ROOT/p)==checksum for p,checksum in matrix["code"].items())
    assert digest(VALID)==VALID_HASH
    devnames={r["name"] for r in lines(DEV)}
    validrows={r["name"]:r for r in lines(VALID)}
    validnames=set(validrows)
    train={r["name"] for r in lines(HERE/"data/train.jsonl")}
    assert len(devnames)==len(validnames)==100 and len(train)==900
    by_id={b["id"]:b for b in checked["blocks"]}
    cohorts=defaultdict(list)
    counts=defaultdict(int)
    finals=[]
    data=[]
    initialization=set()
    for cfg in matrix["configs"]:
        rid=cfg["id"]
        base=HERE/"runs"/rid
        if not (base/"result.json").exists():
            assert terminal["reason"]=="threshold"
            continue
        result=read(base/"result.json")
        initialization.add(digest(base/"initial.pt"))
        ncmd=0
        visits=set()
        if cfg["schedule"]=="mixed":
            groups=[(0,[110,230,484,900])]
        else:
            groups=list(enumerate(SIZES,1))
        stop=False
        for stage,sizes in groups:
            for size in sizes:
                block=by_id[f"{rid}-S{stage}-N{size}"]
                folder=base/f"s{stage}-n{size}"
                stat=read(folder/"train-result.json")
                ncmd+=stat["commands"]
                visits.update(stat["covered"])
                if stage and block["gates"][str(stage)]:
                    break
                if stage and size==sizes[-1]:
                    assert not result["eligible"] and result["failed_stage"]==stage
                    assert (folder/"diagnosis/result.json").exists()
                    assert result["misses"] and result["max_size"]==size
                    stop=True
            if stop:
                break
        assert stop!=result["eligible"]
        if cfg["schedule"]=="mixed":
            assert visits==train
        if result["eligible"]:
            assert digest(HERE/result["weights"])==result["sha256"]
            score=verify_rides(base/"dev/rides.jsonl",devnames)
            assert score==result["score"]
            cohorts[cfg["block"]].append(result)
        counts[cfg["block"]]+=1
        data.append(dict(id=rid,method=cfg["method"],order=cfg["schedule"],commands=ncmd,
                         maps=len(visits),dev=result.get("score"),eligibility=result["eligible"],
                         failed_stage=result.get("failed_stage")))
    assert len(initialization)==1
    if terminal["reason"]=="exhausted":
        assert len(data)==80 and sum(r["order"]=="mixed" and r["maps"]==900 for r in data)==40
    for block,eligible in cohorts.items():
        assert counts[block]==sum(c["block"]==block for c in matrix["configs"])
        nominee=min(eligible,key=lambda a:(-a["score"],a["collisions"],a["id"]))
        folder=HERE/"official"/nominee["sha256"]
        reg=read(folder/"nomination.json")
        assert reg["candidate"]["sha256"]==nominee["sha256"] and reg["validation"]==VALID_HASH
        assert reg["inference"]==digest(ROOT/"results/E-0094/policy_impl.py")
        result=read(folder/"result.json")
        score=verify_rides(folder/"rides.jsonl",validnames)
        verify_recorded_physics(lines(folder/"rides.jsonl"),validrows)
        assert result["hash_weights"]==nominee["sha256"] and result["hash_rides"]==digest(folder/"rides.jsonl")
        assert score==result["successes"] and read(folder/"decision.json")["threshold_reached"]==(score>=50)
        finals.append(dict(block=block,id=nominee["id"],score=score,weights=nominee["weights"],
                           sha256=nominee["sha256"],folder=folder.relative_to(HERE).as_posix()))
    assert finals and (max(r["score"] for r in finals)>=50)==(terminal["reason"]=="threshold")
    best=max(finals,key=lambda r:r["score"])
    if terminal["reason"]=="threshold":
        assert best["sha256"]==terminal["candidate"]["sha256"]
    out=HERE/"result.md"
    table=["# E-0095 · Поэтапное обучение на CUDA","",
        f"Лучший результат на фиксированной E-0020 — **{best['score']}/100**, конфигурация {best['id']}. "
        +("Достигнут порог 50/100." if best["score"]>=50 else "Полностью проверен зарегистрированный конечный перебор; порог 50/100 не достигнут."),
        "",f"Завершено {len(data)} конфигураций, замороженных политик на зачётной сотне — {len({r['sha256'] for r in finals})}. "
        f"Для каждого кандидата учтены все 100 карт, одна поездка на карту. "
        f"[Лучшие веса]({best['weights']}) · [Регистрация кандидата]({best['folder']}/nomination.json) · [100 исходов]({best['folder']}/rides.jsonl)",
        "","| Блок отбора | Снимок | Финиши на E-0020 |","|---|---|---:|"]
    table.extend(f"| {r['block']} | [{r['id']}]({r['folder']}/result.json) | {r['score']}/100 |" for r in finals)
    table+=["","| Конфигурация | Алгоритм и порядок | Команды | Учебные карты | Dev из 100 | Остановка на этапе |",
            "|---|---|---:|---:|---:|---:|"]
    for r in data:
        table.append(f"| [{r['id']}](runs/{r['id']}/result.json) | {r['method']} / {r['order']} | {r['commands']} | {r['maps']} | "
                     f"{r['dev'] if r['dev'] is not None else '—'} | {r['failed_stage'] or '—'} |")
    table+=["","Счёт относится к сохранённой валидационной сотне и данной сетке параметров. "
            "Поэпизодные данные и распределения награды доступны для каждого размера выборки. "
            "[Сверка охвата и награды](coverage-audit.json) · [Манифест](matrix.json) · [Журнал RL](../../docs/experiments/journal.md#поэтапное-обучение-rl)"]
    q_file=HERE/"q-range.json"
    if q_file.exists():
        q_blocks=read(q_file)["diagnostics"]
        counts_q=[q_blocks[name][-1]["above_one"] for name in ("C95-001","C95-003","C95-005")]
        table+=["",f"На 16 общих учебных стартах после достижения максимума первого этапа "
                f"максимальная оценка Q превысила верхнюю границу возврата 1 на {counts_q[0]}, "
                f"{counts_q[1]} и {counts_q[2]} картах соответственно для C95-001, C95-003 и C95-005. "
                "Это измерение относится к указанным снимкам. [Значения по картам](q-range.json)"]
    out.write_text("\n".join(table)+"\n",encoding="utf-8")
    verified=HERE/"completion-audit.json"
    if not verified.exists():
        save(verified,dict(reason=terminal["reason"],configs=data,nominees=finals,best=best,
                           checked_journal_events=logged,common_initial_sha256=next(iter(initialization)),report=digest(out)))
        event("C95-CLOSE","Закрытие серии",f"Проверен итог {best['score']}/100, закрыто конфигураций {len(data)}.",out)

if __name__=="__main__":
    finish()
