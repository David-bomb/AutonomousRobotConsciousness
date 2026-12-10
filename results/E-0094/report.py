"""Сводка и рисунки по сохранённым поездкам; симулятор не запускается."""
import json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"
REG=HERE/"registrations"
EVAL=HERE.parent/"E-0020/evaluation/runs"
COLORS={"q":"#286eac","sarsa":"#c45629","ppo":"#03816a","reinforce":"#8546a1"}


def read(p):
    return json.loads(p.read_bytes())


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def figures(runs, candidate, directory):
    directory.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),sharex=True,sharey=True)
    highest=0
    for method,ax in zip(COLORS,axes.flat):
        size_groups={}
        for run,cfg,res in runs:
            if cfg["method"]!=method or cfg["encoder"]!="cnn" or cfg["reward"]!="base" or cfg["seed"]!=9404:
                continue
            x=(0,*(c["step"] for c in res["checkpoints"]))
            y=(res["initial_dev"]["successes"],*(c["dev"]["successes"] for c in res["checkpoints"]))
            size_groups.setdefault((x,y),[]).append(cfg["size"])
            highest=max(highest,*y)
        for (x,y),sizes in size_groups.items():
            ax.plot(x,y,marker="o",label=", ".join(str(s) for s in sorted(sizes)))
        ax.set_title(method.upper()); ax.grid(alpha=.22)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
        if ax.lines:
            ax.legend(title="Карт train с этой кривой",fontsize=8)
    axes[0,0].set_ylim(-.06*max(1,highest),max(1,highest*1.08))
    axes[0,0].set_xticks([0,131072,262144],["0","131 072","262 144"])
    fig.supxlabel("Учебные команды"); fig.supylabel("Финиши на dev-100")
    fig.tight_layout(); fig.savefig(directory/"learning.png",dpi=150); plt.close(fig)
    path=RUNS/candidate/"result.json" if candidate else None
    if path and path.is_file():
        sampled=rows(RUNS/candidate/(read(path)["selected"]+"-dev.jsonl"))
        label=candidate+" · dev-100"
    else:
        sampled=rows(RUNS/"C94-BASE/episodes.jsonl"); label="Случайная политика · dev-100"
    version=sampled[0]["reward"]
    from math import sqrt
    alpha,boundary,curve={"base":(.01,3,.125),"half":(.005,3,.125),
                         "late":(.01,4,.125),"curve":(.01,3,.25)}[version]
    def cost(t,s):
        x=t/s
        f=sqrt(x) if x<=1 else 1+.5*(x-1)+curve*max(0,x-boundary)**2
        return min(.15,alpha*f)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.2))
    stop=max(250,np.percentile([r["steps"] for r in sampled],99))
    tt=np.linspace(0,stop,250)
    for s in (30,50,80):
        ax.plot(tt,[cost(t,s) for t in tt],label=f"W + H = {s}")
    bins=np.histogram_bin_edges([r["length"] for r in sampled],bins=16)
    for success,color,marker,name in [(0,"#91583a","x","поражение"),(1,"#158261","o","финиш")]:
        group=[r for r in sampled if r["success"]==success]
        if group:
            ax.scatter([r["steps"] for r in group],[r["penalty"] for r in group],s=15,
                       color=color,marker=marker,alpha=.6,label=name)
            bx.hist([r["length"] for r in group],bins=bins,alpha=.6,label=name,color=color)
    bx.axvline(1,ls="--",color="black",lw=1); bx.axvline(boundary,ls="--",color="black",lw=1)
    ax.set(xlabel="Команды поездки",ylabel="Накопленный штраф"); bx.set(xlabel="Команды / (W + H)",ylabel="Число поездок")
    bx.yaxis.set_major_locator(MaxNLocator(integer=True))
    for p in (ax,bx): p.grid(alpha=.2); p.legend(fontsize=8)
    fig.suptitle(label); fig.tight_layout(); fig.savefig(directory/"reward.png",dpi=150); plt.close(fig)


def paired_exploration(pair):
    maps = []
    configs = []
    for run in (pair["control"], pair["variant"]):
        config = read(RUNS/run/"config.json")
        selected = read(RUNS/run/"result.json")["selected"]
        rides = rows(RUNS/run/(selected+"-dev.jsonl"))
        mapped = {r["name"]: r for r in rides}
        assert len(mapped) == len(rides) == 100
        maps.append(mapped)
        configs.append(config)
    control, variant = maps
    assert control.keys() == variant.keys()
    for field in ("method","encoder","budget","seed","members","initial_hash","code"):
        assert configs[0][field] == configs[1][field], (pair["variant"],field)
    def summary(observations):
        records = observations.values()
        coverage = 100 * sum(r["coverage"] for r in records) / len(records)
        early = sum(not r["success"] and r["steps"] <= r["w"]+r["h"] for r in records)
        return coverage, early
    before, after = summary(control), summary(variant)
    changes = [variant[k]["coverage"] - control[k]["coverage"] for k in control]
    return (f"Среднее покрытие поля {before[0]:.2f}% → {after[0]:.2f}%, "
            f"ранние поражения {before[1]} → {after[1]} из 100. "
            f"Число карт с ростом покрытия — {sum(d > 0 for d in changes)}, "
            f"со снижением — {sum(d < 0 for d in changes)}.")


def checkpoint_behavior(all_runs, primary_ids):
    observations=[]
    seen=set()
    finishes_by_map=Counter()
    for run,cfg,result in all_runs:
        train_rows=rows(RUNS/run/"episodes.jsonl")
        if run in primary_ids:
            seen.update(r["name"] for r in train_rows)
            finishes_by_map.update(r["name"] for r in train_rows if r["success"])
        knee=4 if cfg["reward"]=="late" else 3
        for tag,split,s in [("initial","dev",result["initial_dev"])]+[
                (point["tag"],split,point[split]) for point in result["checkpoints"]
                for split in ("train","dev")]:
            rides=train_rows[:s["episodes"]] if split=="train" else rows(RUNS/run/(tag+"-dev.jsonl"))
            groups={}
            for name in ("success","failure"):
                group=s[name]
                if not group["n"]:
                    groups[name]={"n":0}
                    continue
                endings=[r["steps"]/(r["w"]+r["h"]) for r in rides if bool(r["success"])==(name=="success")]
                assert len(endings)==group["n"]
                shares=[sum(test(x) for x in endings)/len(endings) for test in
                        (lambda x:x<=1,lambda x:1<x<=knee,lambda x:x>knee)]
                groups[name]=dict(n=group["n"],length_p50_p90=group["length"],
                                  steps_p50_p90=group["steps"],coverage_p50_p90=group["coverage"],
                                  penalty_p50_p90=group["penalty"],return_p50_p90=group["actual_return"],
                                  root_fraction=shares[0],linear_fraction=shares[1],
                                  quadratic_fraction=shares[2],at_cap=group["reached_cap"])
            observations.append(dict(run=run,seed=cfg["seed"],reward=cfg["reward"],snapshot=tag,
                                split=split,episodes=s["episodes"],finishes=s["successes"],
                                early_losses=s["early_losses"],groups=groups))
    payload=dict(thresholds="x <= 1; 1 < x <= knee; x > knee; knee is 3 or 4 for late",
                 units="x = commands / (W + H); train summaries cumulative over completed episodes",
                 main_training=dict(maps_with_completed_episodes=len(seen),finishes_by_map=finishes_by_map),
                 observations=observations)
    target=HERE/"checkpoint-behavior.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(target)
    return payload["main_training"]


def main():
    all_runs=[]
    for config in sorted(RUNS.glob("*/config.json")):
        result=config.parent/"result.json"
        if not result.is_file() or read(config)["pilot"]:
            continue
        all_runs.append((config.parent.name,read(config),read(result)))
    stop=read(HERE/"stop.json") if (HERE/"stop.json").is_file() else {}
    validation=[]
    for path in sorted(REG.glob("C94-V-*.json")):
        spec=read(path); tag=spec["run"][6:].lower()
        complete=EVAL/("c94-"+tag)/"complete.json"
        decision=HERE/"thresholds"/path.name
        if stop and complete.is_file():
            validation.append((spec,read(complete),complete))
        elif decision.is_file():
            validation.append((spec,read(decision),decision))
    reason={"threshold":"Достигнут порог 86/100","exhausted":"Перебор исчерпан"}.get(stop.get("reason"),"Серия выполняется")
    if (HERE/"pause.json").is_file():
        reason="Серия на паузе по команде пользователя"
    base=[r for r in all_runs if r[1]["seed"]==9404 and r[1]["reward"]=="base" and r[1]["encoder"]=="cnn"]
    primary_training=checkpoint_behavior(all_runs,{run for run,_,_ in base})
    text=["# E-0094. Результаты обучения по памяти карты","",f"**{reason}.** Закрыто {len(base)} из 28 основных сочетаний. Полных зачётных оценок — {len(validation)}.",
          "","Случайный контроль прошёл 0/100 на dev при 3465 командах. Начальные веса каждого варианта проверены на тех же картах. Значения dev используются при выборе снимков. [Размеры полей и сочетания числа станций на каждом объёме train](runs/C94-AUDIT/subsets-summary.json)",
          "","## Сравнение на dev-100","",
          "Число финишей выбранного обученного снимка при общем бюджете 262 144 команды и исходной награде. Прочерк означает, что вариант ещё не завершён.",
          "","| Алгоритм / карт train | 10 | 50 | 100 | 200 | 500 | 700 | 1000 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    scores={(c["method"],c["size"]):next(p["dev"]["successes"] for p in r["checkpoints"] if p["tag"]==r["selected"]) for _,c,r in base}
    for method in COLORS:
        text.append("| "+method.upper()+" | "+" | ".join(str(scores.get((method,n),"—")) for n in (10,50,100,200,500,700,1000))+" |")
    if len(scores)==28:
        comparisons=[(scores[m,10],scores[m,1000]) for m in COLORS]
        improved=sum(large>small for small,large in comparisons)
        lower=sum(large<small for small,large in comparisons)
        text.extend(["", f"При переходе с 10 учебных карт на 1000 число финишей на dev выросло "
                     f"у {improved} из четырёх алгоритмов, снизилось у {lower} и осталось прежним "
                     f"у {4-improved-lower}. Промежуточные размеры приведены в таблице."])
    if base:
        episodes=sum(r["train"]["episodes"] for _,_,r in base)
        successes=sum(r["train"]["successes"] for _,_,r in base)
        commands=sum(r["steps"] for _,_,r in base)
        selected=[next(c["dev"] for c in r["checkpoints"] if c["tag"]==r["selected"]) for _,_,r in base]
        coverage=[100*s["coverage"] for s in selected]
        collisions=[100*s["bump_rate"] for s in selected]
        early=[s["early_losses"] for s in selected]
        text.extend(["", f"В основных обучениях финишный бонус получен {successes} раз "
                     f"за {episodes:,} завершённых поездок ({100*successes/episodes:.3f}%) "
                     f"и {commands:,} выполненных команд.".replace(","," ")])
        wins=primary_training["finishes_by_map"]
        assert sum(wins.values())==successes
        text.append(f"Число разных учебных карт с финишем — {len(wins)} из "
                    f"{primary_training['maps_with_completed_episodes']} карт с завершёнными поездками. "
                    "Повторные поездки по одной карте учтены в знаменателе один раз.")
        text.extend(["", f"На dev-100 выбранные снимки раскрывали в среднем от {min(coverage):.2f}% "
                     f"до {max(coverage):.2f}% площади карты. На столкновения приходилось "
                     f"{min(collisions):.1f}–{max(collisions):.1f}% команд. Число ранних поражений "
                     f"за первые W + H команд составляло от {min(early)} до {max(early)} на сотню."])
    text.extend(["","[Награда, длина поездок и покрытие на каждом снимке для train и dev](checkpoint-behavior.json) · [Независимый пересчёт движения и расхода ресурсов по командам](runs/C94-TRACE-PHYS/)",
                 "","## Отдельные обучения","",
                 "| Запуск | Метод, карты | Seed | Награда, вход | Учебные карты / эпизоды | Финиши train | Dev до → выбранный | Снимок |",
                 "|---|---|---:|---|---|---:|---|---|"])
    best_dev=None
    def best_score(row):
        return max((c["dev"]["successes"],c["dev"]["coverage"],-c["dev"]["bump_rate"]) for c in row[2]["checkpoints"])
    if all_runs:
        best_dev=max(all_runs,key=best_score)[0]
    for run,cfg,res in all_runs:
        chosen=next(c for c in res["checkpoints"] if c["tag"]==res["selected"])
        t=res["train"]
        text.append(f"| [{run}](runs/{run}/result.json) | {cfg['method']}, {cfg['size']} | {cfg['seed']} | {cfg['reward']}, {cfg['encoder']} | {t['maps']} / {t['episodes']} | {t['successes']} | {res['initial_dev']['successes']} → {chosen['dev']['successes']} | [Снимок](runs/{run}/{res['selected']}.pt) |")
    paired=[]
    for run,cfg,res in all_runs:
        if cfg["reward"]!="base" or (cfg["seed"]==9404 and cfg["encoder"]=="cnn"):
            continue
        control=read(REG/(run+".json"))["parent"]
        before=read(RUNS/control/"result.json")
        previous=next(c["dev"] for c in before["checkpoints"] if c["tag"]==before["selected"])
        current=next(c["dev"] for c in res["checkpoints"] if c["tag"]==res["selected"])
        change="CNN → average pooling" if cfg["encoder"]=="pool" else "seed 9404 → 9405"
        paired.append(f"| [{control}](runs/{control}/result.json) | [{change}](runs/{run}/result.json) | "
                      f"{previous['successes']} → {current['successes']} | "
                      f"{100*previous['coverage']:.2f} → {100*current['coverage']:.2f} | "
                      f"{previous['early_losses']} → {current['early_losses']} |")
    if paired:
        text.extend(["","## Повторы и пространственное усреднение","",
                     "Сравнение выбранных снимков на одних и тех же 100 картах dev при исходной награде. "
                     "Смена seed меняет начальные веса, выбор действий при обучении и порядок учебных карт.",
                     "","| Контроль | Изменение | Финиши из 100 | Среднее покрытие, % | Ранние поражения из 100 |",
                     "|---|---|---:|---:|---:|",*paired])
    text+=["","## Зачёт на validation-100",""]
    text+=["Все кандидаты проходят одну фиксированную сотню. В каждом семействе по десять карт.",""]
    best_val=None
    for spec,result,p in validation:
        model=spec["candidate"]
        if not stop:
            verdict="порог достигнут" if result["threshold_reached"] else "порог не достигнут"
            text.append(f"- [{spec['run']}](thresholds/{p.name}) · {model}, {verdict}.")
            continue
        text.append(f"- [{spec['run']}](../E-0020/evaluation/runs/{p.parent.name}/complete.json) · {model}, **{result['score']}/100**. По семействам — "+", ".join(f"{n} {v}" for n,v in result["by_family"].items())+".")
    if validation and stop:
        validation.sort(key=lambda v:v[1]["finished"])
        spec, verified, outcome = max(validation,key=lambda v:v[1]["score"])
        best_val = spec["candidate"]
        selected = read(RUNS/best_val/"result.json")["selected"]
        ties = sum(v[1]["score"] == verified["score"] for v in validation)
        tie_note = f" Кандидатов с таким счётом — {ties}. Указан первый по времени зачёта." if ties > 1 else ""
        text.extend(["", f"Наивысший зачётный результат — {verified['score']}/100. "
                     f"[Веса {best_val}](runs/{best_val}/{selected}.pt) · "
                     f"[100 поездок и команды](../E-0020/evaluation/runs/{outcome.parent.name}/outcomes.jsonl)."+tie_note])
    elif not validation:
        text.append("Полная оценка ожидается.")
    candidate=best_val or best_dev
    replay=RUNS/"C94-DEV-WORKER-200/result.json"
    if replay.is_file():
        checked=read(replay)
        text.extend(["", f"Штатный CPU-пакет Q/200 повторно получил публичные снимки со всех "
                     f"{checked['dev_maps']} карт dev. Число сравнённых с GPU команд — "
                     f"{checked['commands']}, расхождений — {len(checked['mismatches'])}. "
                     "[Ведомость сверки](runs/C94-DEV-WORKER-200/result.json)"])
    figures(all_runs,candidate,HERE/"figures")
    text+=["","## Ходы и награда","", "![Финиши по контрольным точкам](figures/learning.png)","",
           "![Штраф и фактические длины](figures/reward.png)",""]
    if candidate:
        result=read(RUNS/candidate/"result.json")
        sampled=rows(RUNS/candidate/(result["selected"]+"-dev.jsonl"))
        text.append(f"Поездки выбранного снимка {candidate} на dev-100. Покрытие — доля поля в объединении окон 3 × 3.")
        text+=["","| Исход | Число | Ходы, медиана / p90 | Покрытие, медиана / p90 | Штраф, медиана / p90 | Столкновения | Въезды F / R |","|---|---:|---|---|---|---:|---|"]
        for flag,caption in [(1,"Финиш"),(0,"Поражение")]:
            group=[r for r in sampled if r["success"]==flag]
            if not group:
                text.append(f"| {caption} | 0 | — | — | — | — | — |"); continue
            vals=[" / ".join(f"{x:.3g}" for x in np.percentile([r[k] for r in group],[50,90])) for k in ("steps","coverage","penalty")]
            text.append(f"| {caption} | {len(group)} | "+" | ".join(vals)+f" | {sum(r['bumps'] for r in group)} | {sum(r['refuels'] for r in group)} / {sum(r['repairs'] for r in group)} |")
        text+=["","Причины завершения по этой сотне: "+", ".join(f"{k} {v}" for k,v in Counter(r["status"] for r in sampled).items())+"."]
    decisions=sorted(REG.glob("*-decision.json"))
    if decisions:
        text.extend(["","### Парные изменения награды",""])
    for path in decisions:
        d=read(path); first=d["first"]
        cfg=read(RUNS/first["variant"]/"config.json")
        version=cfg["reward"]
        metric={"half":"ранние поражения","late":"финиши на крупных картах","curve":"поражения после застоя"}[version]
        sign=1 if version=="late" else -1
        text.append(f"- [{first['variant']}](registrations/{path.name}). Решение — "+("принять" if d["accepted"] else "сохранить прежнюю награду")+".")
        for pair in (first,d["second"]):
            if pair is None:
                continue
            pair_cfg=read(RUNS/pair["variant"]/"config.json")
            seed=pair_cfg["seed"]
            text.append(f"  - Seed {seed}. Приобретено {len(pair['gained'])} финишей, потеряно {len(pair['lost'])}. {metric.capitalize()} на dev-100: {sign*pair['before']} → {sign*pair['after']}.")
            text.append("    "+paired_exploration(pair))
            rescore=REG/(first["control"]+f"-RESCORE-{version.upper()}-{seed}-result.json")
            rows_dev=[r for r in read(rescore)["rows"] if r[0]=="dev"]
            changed=sum(abs(r[4]-r[5])>1e-12 for r in rows_dev)
            text.append(f"    При тех же действиях штраф изменился в {changed}/{len(rows_dev)} поездках dev, среднее значение {np.mean([r[4] for r in rows_dev]):.5f} → {np.mean([r[5] for r in rows_dev]):.5f}.")
    interrupted=sorted(RUNS.glob("*/interrupted.json"))
    if interrupted:
        text+=["","### Прерванные обучения",""]
        for path in interrupted:
            details=read(path)
            text.append(f"- [{path.parent.name}](runs/{path.parent.name}/interrupted.json). {details['reason']} Повтор — {details['retry']}.")
            comparison=RUNS/"C94-AUDIT"/(path.parent.name+"-recovery.json")
            if comparison.is_file():
                item=read(comparison)
                text.append(f"  Снимок {item['tag']}. При совпадающих начальных весах команды "
                            f"разошлись на {len(item['different_commands'])} из {item['maps']} карт dev, "
                            f"терминальный исход изменился на {len(item['changed_terminal_status'])}. "
                            f"[Сверка весов и поездок](runs/C94-AUDIT/{comparison.name})")
    if (HERE/"pause.json").is_file():
        text.extend(["","## Точка продолжения","",
                     "Серия на паузе. Пороговые решения приведены в разделе зачёта."])
    text+=["","Незакрытые основные сочетания: "+(", ".join(f"{m}/{n}" for n in (200,10,50,100,500,700,1000) for m in COLORS
                         if not any(row[1]["size"]==n and row[1]["method"]==m for row in base)) or "нет")+".",
           "","[Условия опыта](../../docs/experiments/E-0094-cnn-rl.md) · [Журнал](../../docs/experiments/journal.md)"]
    (HERE/"result.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print(reason,len(base),len(validation),candidate)


if __name__=="__main__":
    main()

