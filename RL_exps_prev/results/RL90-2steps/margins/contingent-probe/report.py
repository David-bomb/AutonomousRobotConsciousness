"""Recheck every physical trace, summarize paired starts and seal the portable release."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import shutil
import zipfile
from replay import bank, replay

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
SOURCE=ROOT/"results/RL90-2steps/transfer/topology/selected"
STAGES=("physical","physical-mixed","physical-replication")
CODE=("build.cmd","topo.cpp","probe.inc","guided.inc","family.inc","stock.inc","mixture.inc",
      "controller.py","temperature_controller.py","precise_controller.py","physical.py",
      "precise_physical.py","replay.py","report.py","preregister.md","method-amendment.md",
      "replication-plan.md","verify_particles.py","particle-audit.json","contingent.dll","precise.dll","maps.bin")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")


def rows_for(stage):
    folder=HERE/stage
    manifest=json.loads((folder/"bank.json").read_bytes())
    return [json.loads((folder/(n+".json")).read_bytes()) for n,_ in manifest["ids"]]


def main():
    release=HERE/"release"
    release.mkdir(exist_ok=True)
    for name in CODE:
        shutil.copy2(HERE/name,release/name)
    lookup={r["name"]:r for r in bank("data/train.jsonl")}
    pre=[]; allrows=[]; stages={}; diagnostics=Counter(); examples={}
    for stage in STAGES:
        raw=rows_for(stage)
        s=json.loads((HERE/stage/"summary.json").read_bytes())
        replayed=0
        assert len(raw)==48==len({r["geometry"] for r in raw})
        for r in raw:
            assert r["geometry"]==lookup[r["name"]]["geometry"]
            for trip in r["trips"].values():
                replayed+=replay(lookup[r["name"]],trip)
            if stage!="physical":
                for k,v in r["examples"].items():
                    if not isinstance(v,dict):
                        continue
                    size=v.get("gain",v.get("difference",0))
                    if size>examples.get(k,{}).get("size",0):
                        examples[k]=dict(stage=stage,name=r["name"],size=size,**v)
        assert replayed==s["actions"]
        stages[stage]=s
        if stage=="physical":
            pre=raw
        else:
            allrows.extend(raw)
            diagnostics.update(s["statistics"])
    assert len({r["geometry"] for r in allrows})==96
    for a,b in zip(pre,allrows[:48]):
        assert a["name"]==b["name"]
        for m in ("plan-old","adapt-old"):
            assert a["trips"][m]["actions"]==b["trips"][m]["actions"]
    primary=list(allrows[0]["trips"])
    counts={}
    for m in primary:
        trips=[r["trips"][m] for r in allrows]
        counts[m]=dict(outcomes=dict(Counter(t["outcome"] for t in trips)),
                       first=sum(bool(t["first"]) for t in trips),both=sum(t["both"] for t in trips))
    pairs={}
    for fam in ("plan","adapt"):
        for mode in (k for k in primary if k.startswith(fam+"-") and not k.endswith("-old")):
            changed=[]; lost=[]; saved=[]
            for r in allrows:
                a,b=r["trips"][fam+"-old"],r["trips"][mode]
                if a["actions"]!=b["actions"]:
                    changed.append(r["name"])
                if (a["outcome"]=="SUCCESS")!=(b["outcome"]=="SUCCESS"):
                    (saved if b["outcome"]=="SUCCESS" else lost).append(r["name"])
            pairs[mode]=dict(changed=changed,rescued=saved,lost=lost)
    basefiles={f.name:sha(f) for f in SOURCE.iterdir() if f.is_file()}
    assert sha(HERE/"maps.bin")==basefiles["maps.bin"]
    parent_seal=json.loads((SOURCE/"seal.json").read_bytes())
    assert all(basefiles[k]==v for k,v in parent_seal["files"].items())
    inputhash=sha(ROOT/"results/E-0016/data/train.jsonl")
    group=examples["different_second"]
    md=["# Цена будущего наблюдения при двухходовой пробе","",
        "На каждой из двух учебных панелей все варианты прошли 48 штатных стартов до терминального исхода. Ни одна политика не обучалась на результатах этих поездок. Пороги и веса опубликованного probePlanRisk сохранены.","",
        "| Выбор будущего хода | Финиш, первая панель | Финиш, повтор | Любая станция на 96 | Обе станции на 96 | Отличий траекторий от своего родителя |",
        "|---|---:|---:|---:|---:|---:|"]
    for k in primary:
        get=lambda stage:stages[stage]["summary"][k]["outcomes"].get("SUCCESS",0)
        c=counts[k]
        md.append(f"| {k} | {get('physical-mixed')}/48 | {get('physical-replication')}/48 | {c['first']} | {c['both']} | {len(pairs.get(k,{}).get('changed',[]))} |")
    n=diagnostics["first_action_values"]
    pp=json.loads((HERE/"particle-audit.json").read_bytes())["counts"]
    phase_pairs=pairs["plan-window-all"]
    md+=["","Варианты plan используют маршрутный запрет probePlanRisk. Варианты adapt используют исходный probeAdapt. Суффикс old обозначает родителя. В вариантах distance и window меняется только ожидаемая ценность после двух шагов. В вариантах с окончанием all фиксированное групповое решение участвует также в расчёте сожаления, потери и ценности продолжения.","",
         "## Результаты измерений","",
         f"Полный пересчёт probePlanRisk по наблюдаемому окну дал {len(phase_pairs['rescued'])} новых финишей и {len(phase_pairs['lost'])} потерь на тех же 96 стартах. Отличались {len(phase_pairs['changed'])} траекторий. Наблюдаемое изменение маршрутной оценки само по себе не дало оснований выдвигать этот вариант на центральную квалификацию.","",
         f"В {diagnostics['views']} уникальных вычислениях по наблюдениям и предыдущей паре датчиков проверены {n} допустимых первых действий. По {diagnostics['window_improves']} из них окно увеличило ожидаемую маршрутную ценность относительно группирования только по дальностям. Средний прирост по всем действиям составил {diagnostics['window_gain_sum']/n:.7f}. Среднее превышение свободного посветового максимума над выполнимым выбором составило {diagnostics['oracle_gap_sum']/n:.7f}; положительная разность встречалась {diagnostics['per_world_optimistic']} раз.",
         "",f"Опубликованная эвристика оказалась выше полной условной оценки в {diagnostics['legacy_above_full']} случаях и ниже в {diagnostics['legacy_below_full']}. В исходной эвристике событие отката зависит от изменений дальностей, а среди остальных ходов выбирается посветовый максимум. В новых вариантах используются абсолютные будущие дальности. Получение полного окна даёт дополнительную информацию.",
         "",f"Для {diagnostics['group_values_recomputed']} групп независимо просуммированы опубликованные ядром восемь взвешенных ценностей. Во всех расчётах воспроизведены max по группам, вложение полных окон в группы дальностей и границы weak ≤ full ≤ посветовый максимум. Пример {group['name']}, шаг {group['step']}, действие {group['first']}, ожидаемые дальности {group['distances']}. При одинаковых дальностях различимые окна дают выигрыш {group['size']:.6f} в ожидаемой ценности. Битовые маски окон, действия и восемь взвешенных оценок сохранены в examples.json.",
         "",f"Дополнительно на {pp['particle_worlds']} завершениях карты с точными датчиками штатная среда Python независимо воспроизвела {pp['first_observations_verified']} следующих окон с обеими дальностями. Проверены {pp['two_step_physics']} двухшаговых переходов при обеих фазах исправности, из них {pp['second_collisions']} вторых действий оказались заблокированы. Журнал находится в particle-audit.json.",
         "","## Область вывода","",
         "Панели состоят из 96 различных геометрий исходного E-0016/data/train (позиции 56–67 и 68–79 отдельно в H1–H4). Выбор этих карт не устанавливает независимость от всей родословной wave4. Решатель получает штатное Observation и две прошлые дальности. Карта уровня доступна только физической среде и отдельному проверяющему перемещений. Результаты контрольных сотен и центральных банков в пилоте не использовались.",
         "","Окно строится из девяти битов проходимости. При заданном первом ходе позиции станций и выхода одинаковы во всех гипотезах и однозначно дополняют эти биты до символьного окна. Заблокированный второй ход тратит топливо и ресурс времени без обслуживания. Полная физика использует период 2. Внутри приближённой маршрутной оценки, как у родителя, невидимая фаза исправности фиксируется консервативно (2h−1); после двух пробных шагов используется маршрутная оценка по гипотетической карте. Смесь включает частицы с ненулевой ошибкой датчиков при сохранении штатных весов. Карта, время до финиша и будущие показания фактического заезда политике неизвестны.",
         "","## Воспроизведение","",
         "Используйте Python из Diplom/venv. Из каталога пакета запустите `build.cmd precise`, затем `python -B precise_physical.py` и `python -B precise_physical.py --replicate`. Для вспомогательной раздельной по температурам реализации доступны `build.cmd` и `python -B physical.py`. Скрипты восстанавливают файл незавершённой поездки с её исходного старта. Для независимого пересчёта в чистой копии рядом с исходниками нужны maps.bin, указанные нативные библиотеки и доступный DIPLOM_ROOT. Канонический родитель расположен в results/RL90-2steps/transfer/topology/selected.",
         "","Точка входа `controller.load('plan-window-all').scores(view, previous)` возвращает восемь оценок в порядке Move. В обычном интерфейсе допускается scores(view), который хранит только предыдущую пару датчиков. Начальный выбор по умолчанию соответствует plan-window-all и служит воспроизведению пилота.",
         "","Архив raw.zip содержит исходные карты обеих панелей по именам и геометриям, все наборы действий с конечными ресурсами, примеры условных оценок и сводки стадий. Предварительный прогон, в котором выбор допускался отдельно при двух температурах, сохранён в physical/. Порядок регистрации зафиксирован в preregister.md, method-amendment.md и replication-plan.md."]
    (release/"README.md").write_text("\n".join(md)+"\n",encoding="utf8")
    dump(release/"examples.json",examples)
    result=dict(stages=stages,combined=dict(maps=96,counts=counts,pairs=pairs,diagnostics=diagnostics),
                independent_replay=dict(trips=sum(v["trips"] for v in stages.values()),
                                        actions=sum(v["actions"] for v in stages.values())),
                original_train_sha256=inputhash,parent_hashes=basefiles,particle_audit=pp)
    dump(release/"results.json",result)
    with zipfile.ZipFile(release/"raw.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for stage in STAGES:
            for f in sorted((HERE/stage).glob("*.json")):
                z.write(f,stage+"/"+f.name)
        z.writestr("train-maps.jsonl","".join(json.dumps(lookup[r["name"]],ensure_ascii=False)+"\n" for r in allrows))
    with zipfile.ZipFile(release/"raw.zip") as z:
        assert z.testzip() is None
    reg=dict(files={f.name:sha(f) for f in sorted(release.iterdir()) if f.is_file() and f.name!="registration.json"},
             parent_sha256=basefiles["seal.json"],panels=[48,48])
    dump(release/"registration.json",reg)
    print(result["independent_replay"],counts,pairs,flush=True)


if __name__=="__main__":
    main()
