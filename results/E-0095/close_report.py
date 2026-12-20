"""После терминального события сверить план с первичными записями и собрать отчёт."""
from collections import Counter, defaultdict
from common import (HERE, JOURNAL, ROOT, SIZES, VALID, VALID_HASH, append_journal, digest,
                    event, journal_row, lines, nomination_for, read, resume_lines, save, verified_matrix)
from block_restore import saved_assessment, verified_candidate
from runtime import assess_rows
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

def verify_journal(*, repair_close=False):
    section=JOURNAL.read_text(encoding="utf-8").split("## Поэтапное обучение RL",1)[1].split("## Запуски новой серии",1)[0]
    actual=Counter(s for s in section.splitlines() if " | E-0095 | " in s)
    expected=Counter()
    closing=None
    for record in lines(HERE/"events.jsonl"):
        if not (HERE/record["artifact"]).is_file():
            raise ValueError(f"Missing journal artifact: {record['artifact']}")
        row=journal_row(record)
        expected[row]+=1
        if record["run"]=="C95-CLOSE":
            if closing is not None:
                raise ValueError("Duplicate closure in the E-0095 event log")
            closing=row
    if repair_close and closing and expected-actual==Counter([closing]) and not actual-expected:
        append_journal(closing)
        return verify_journal()
    if actual!=expected:
        raise ValueError("The E-0095 journal differs from its event log")
    return sum(actual.values())


def ensure_closure(completion):
    """Recover the publication gap between the JSONL event and its Markdown row."""
    out=HERE/"result.md"
    if digest(out)!=completion["report"]:
        raise ValueError("Report changed since completion")
    score=completion["best"]["score"]
    count=len(completion["configs"])
    summary=f"Проверен итог {score}/100, закрыто конфигураций {count}."
    records=resume_lines(HERE/"events.jsonl")
    closed=[r for r in records if r["run"]=="C95-CLOSE"]
    if closed:
        if len(closed)!=1 or (closed[0]["action"],closed[0]["summary"],closed[0]["artifact"])!=(
                "Закрытие серии",summary,out.name):
            raise ValueError("Conflicting E-0095 closure")
        return verify_journal(repair_close=True)
    verify_journal()
    event("C95-CLOSE","Закрытие серии",summary,out)
    return verify_journal()


def select_candidates(terminal, *, refresh):
    """Recompute selection using only the training archive and dev."""
    if terminal["reason"] not in ("threshold","exhausted"):
        raise ValueError("Unknown E-0095 terminal event")
    matrix=verified_matrix()
    if refresh:
        audit()
    checked=read(HERE/"coverage-audit.json")
    if any(d["requires_continuation"] for d in checked["promotion_discrepancies"]):
        raise ValueError("Unresolved E-0095 stage gate")
    dev=assess_rows("dev")
    train={r["name"] for r in lines(HERE/"data/train.jsonl")}
    if len(dev)!=100 or len({r["name"] for r in dev})!=100 or len(train)!=900:
        raise ValueError("Unexpected E-0095 training or dev cohort")
    by_id={b["id"]:b for b in checked["blocks"]}
    cohorts=defaultdict(list)
    counts=defaultdict(int)
    data=[]
    initialization=set()
    missing=False
    for cfg in matrix["configs"]:
        rid=cfg["id"]
        base=HERE/"runs"/rid
        if not (base/"result.json").exists():
            if terminal["reason"]!="threshold":
                raise ValueError(f"Missing terminal configuration: {rid}")
            missing=True
            continue
        if missing:
            raise ValueError(f"Gap before completed configuration {rid}")
        result=verified_candidate(HERE,cfg,read(base/"result.json"),dev)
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
                    if (result["eligible"] or result["failed_stage"]!=stage
                            or not result["misses"] or result["max_size"]!=size):
                        raise ValueError(f"Invalid stopping evidence for {rid}")
                    stop=True
            if stop:
                break
        if stop==result["eligible"] or (cfg["schedule"]=="mixed" and visits!=train):
            raise ValueError(f"Wrong eligibility or map coverage for {rid}")
        if result["eligible"]:
            if HERE/result["weights"]!=folder/"weights.pt":
                raise ValueError(f"Wrong final block for {rid}")
            cohorts[cfg["block"]].append(result)
        counts[cfg["block"]]+=1
        data.append(dict(id=rid,method=cfg["method"],order=cfg["schedule"],commands=ncmd,
                         maps=len(visits),dev=result.get("score"),eligibility=result["eligible"],
                         failed_stage=result.get("failed_stage")))
    if len(initialization)!=1 or not cohorts:
        raise ValueError("Missing nominees or inconsistent initialization")
    if terminal["reason"]=="exhausted" and terminal.get("configs")!=len(data):
        raise ValueError("Wrong number of completed configurations")
    nominations={}
    for block,eligible in cohorts.items():
        if counts[block]!=sum(c["block"]==block for c in matrix["configs"]):
            raise ValueError(f"Incomplete selection block: {block}")
        expected=nomination_for(HERE,block,eligible,ROOT/"results/E-0094/policy_impl.py",VALID_HASH)
        nominations[block]=expected
    if terminal["reason"]=="threshold":
        last=matrix["configs"][len(data)-1]["block"]
        if last not in nominations:
            raise ValueError("No nominee for the terminal block")
        nominee=nominations[last]["candidate"]
        folder=HERE/"official"/nominee["sha256"]
        if terminal["candidate"]!=nominee or terminal["official"]!=folder.relative_to(HERE).as_posix():
            raise ValueError("Wrong terminal nominee")
    return data,next(iter(initialization)),nominations


def final_row(terminal, expected, score):
    nominee=expected["candidate"]
    if (type(score) is not int or not 0<=score<=100
            or (score>=50)!=(terminal["reason"]=="threshold" and terminal["candidate"]==nominee)):
        raise ValueError(f"Invalid threshold result for {expected['block']}")
    return dict(block=expected["block"],id=nominee["id"],score=score,weights=nominee["weights"],
                sha256=nominee["sha256"],folder=f"official/{nominee['sha256']}")


def verified_finals(terminal,nominations):
    for block,expected in nominations.items():
        folder=HERE/"official"/expected["candidate"]["sha256"]
        if read(folder/"nomination.json")!=expected:
            raise ValueError(f"Invalid nomination for {block}")
    diagnose()
    # The dev ranking and every original nomination must agree before loading the cohort.
    if digest(VALID)!=VALID_HASH:
        raise ValueError("Unexpected assessment cohort")
    rows=lines(VALID)
    validrows={r["name"]:r for r in rows}
    if len(rows)!=100 or len(validrows)!=100:
        raise ValueError("Expected 100 distinct assessment maps")
    finals=[]
    for block,expected in nominations.items():
        nominee=expected["candidate"]
        folder=HERE/"official"/nominee["sha256"]
        result=saved_assessment(HERE,folder,nominee["id"]+"-V100","Зачёт E-0020",
                                HERE/nominee["weights"],rows)
        score=verify_rides(folder/"rides.jsonl",set(validrows))
        verify_recorded_physics(lines(folder/"rides.jsonl"),validrows)
        decision=read(folder/"decision.json")
        if (score!=result["successes"] or type(decision.get("threshold_reached")) is not bool
                or decision!=dict(threshold_reached=score>=50,total=100,weights=nominee["sha256"])):
            raise ValueError(f"Invalid threshold decision for {block}")
        finals.append(final_row(terminal,expected,score))
    return finals


def completion_record(terminal,data,initialization,finals):
    return dict(reason=terminal["reason"],configs=data,nominees=finals,
                best=max(finals,key=lambda r:r["score"]),common_initial_sha256=initialization)


def render_report(completion):
    data,finals,best=completion["configs"],completion["nominees"],completion["best"]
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
    return "\n".join(table)+"\n"


def verify_existing(saved,expected):
    """Check both representations before repairing any journal entry."""
    if (type(saved["best"]["score"]) is not int or any(saved.get(k)!=v for k,v in expected.items())
            or (HERE/"result.md").read_text(encoding="utf-8")!=render_report(expected)):
        raise ValueError("Existing completion differs from the verified result")
    ensure_closure(dict(expected,report=saved["report"]))


def verify_completion():
    """Recover an old marker without loading the final maps, nominations or rides."""
    saved=read(HERE/"completion-audit.json")
    terminal=read(HERE/"terminal.json")
    data,initialization,nominations=select_candidates(terminal,refresh=False)
    # Scores for the sealed cohort are checked against the published report here.
    # Only an explicit full rebuild verifies those scores from the original rides.
    if len(saved["nominees"])!=len(nominations):
        raise ValueError("Wrong number of nominees in saved completion")
    finals=[final_row(terminal,nomination,row["score"])
            for nomination,row in zip(nominations.values(),saved["nominees"])]
    verify_existing(saved,completion_record(terminal,data,initialization,finals))


def finish():
    terminal=read(HERE/"terminal.json")
    data,initialization,nominations=select_candidates(terminal,refresh=True)
    finals=verified_finals(terminal,nominations)
    completion=completion_record(terminal,data,initialization,finals)
    verified=HERE/"completion-audit.json"
    if verified.exists():
        verify_existing(read(verified),completion)
        return
    out=HERE/"result.md"
    content=render_report(completion)
    temporary=out.with_suffix(".md.tmp")
    temporary.write_text(content,encoding="utf-8")
    temporary.replace(out)
    completion["report"]=digest(out)
    completion["checked_journal_events"]=ensure_closure(completion)
    save(verified,completion)


if __name__=="__main__":
    finish()
