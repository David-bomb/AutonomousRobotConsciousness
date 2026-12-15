"""Publishable evidence with complete sibling movements, model inputs, split banks, traces and reports."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from contact_banks import HERE,OLD,RUN,DIP,LARGE,GEN,sha,put,rows
def read(n):return json.loads((HERE/n).read_bytes())
def mkdirzip(name,inputs):
    dest=HERE/name
    if not dest.exists():
        tmp=dest.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p,member in inputs:z.write(p,member)
        tmp.rename(dest)
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and len(z.namelist())==len(inputs)
def write_text(p,value):
    b=value.encode()
    if p.exists():assert p.read_bytes()==b
    else:p.write_bytes(b)
def pct(a,b):return f"{a}/{b} ({100*a/b:.1f}%)" if b else "0/0"
def table(header,rows):
    return ["| "+" | ".join(header)+" |","|"+"---|"*len(header),*["| "+" | ".join(map(str,r))+" |" for r in rows],""]
def report():
    f=read("fit-report.json");freeze=read("freeze.json");v=read("validation-forecasts.json");pkg=read("package-check.json")
    joint=read("combined-physical.json");holds=[read(f"hold-{k}-physical.json") for k in (1,2)]
    replay=[read(f"hold-{k}-primary-replay.json") for k in (1,2)]
    archive=read("archived-endpoint-comparison.json");mech=read("archived-contact-mechanisms.json")
    audits={k:read(k+"-branch-audit.json") for k in ("archived","fit","validation")}
    e=read("exclusion-audit.json");w=lambda data,arm:data["arms"][arm]["outcomes"].get("SUCCESS",0)
    line=["# Цена первого контакта при штатном продолжении","",
        f"На двух новых сотнях модель фактического контакта достигла финиша на {w(holds[0],'contact')}/100 и {w(holds[1],'contact')}/100 карт. Волна 9 на тех же стартах завершила {w(holds[0],'wave9')} и {w(holds[1],'wave9')}, модель градиента — {w(holds[0],'gradient')} и {w(holds[1],'gradient')}. Параметры и веса выбраны до первой поездки на этих сотнях.","",
        "У контактной модели шесть приобретённых успехов и одна потеря относительно W9. В четырёх приобретениях W9 погибла до обслуживания, а контактная модель попала на F. Ещё одну карту спас переход с первого R на F, одну — более раннее прибытие на тот же адрес. В потерянной поездке W9 дошла до F, а контактная модель исчерпала ресурс до первой станции. Оба банка показали положительную разницу к W9, точный парный p = 0,125. На этих данных рубеж 90 финишей в каждой сотне остался открытым.","",
        f"В отдельном повторе опубликованная модель заново выбрала все {sum(r['steps'] for r in replay):,} действий в 200 поездках от A до терминала. С первичными журналами в обоих банках совпали каждое движение, конечная клетка, ресурсы и счётчики обслуживания.","",
        "## Реальные полные заезды",""]
    ans=[]
    for k in joint["arms"]:
        ps=[t["paired"].get("wave9 -> "+k,{"gain":[],"loss":[]}) for t in holds]
        a=joint["arms"][k]
        ans.append([k,w(holds[0],k),w(holds[1],k),*[f"+{len(p['gain'])}/−{len(p['loss'])}" for p in ps],
             a["first_kind"].get("F",0),a["first_kind"].get("R",0),a["first_kind"].get("none",0)])
    line+=table(["Контроллер","891131701, из 100","891131702, из 100","К W9 на 701","К W9 на 702","Сначала F","Сначала R","Без контакта"],ans)
    line+=["Модель получает штатное Observation и два последних реальных показания расстояний F/R. На развилках измерялся один принудительный физический ход. Затем обычная волна 9 продолжала движение до первого фактического пополнения либо терминала. В отборе и на двух отложенных сотнях у каждой политики свой отдельный симулятор, своё начальное A и один непрерывный заезд. Ветвление использовалось при формировании учебных примеров.","",
      "older-nearest — ранее замороженная политика ближайшей станции. gradient — отдельная сеть с теми же публичными входами, обученная знакам расстояний до F и R. contact использует два независимо обученных предиктора фактического контакта. type-only, time-only и sparse-terminal меняют способ ранжирования в той же замороженной модели. Выбор первого типа, времени и уровня запаса в штатной политике основан на прогнозах.","",
      "## Где изменился результат",""]
    for k in ("wave9","gradient","older-nearest"):
        pair=joint["paired"][k+" -> contact"]
        line.append(f"- Относительно {k} получено +{len(pair['gain'])}/−{len(pair['loss'])}, точный двусторонний критерий Мак-Немара p = {pair['exact_mcnemar']:.3f}. Приобретённые карты — {', '.join(pair['gain']) or '—'}. Потерянные — {', '.join(pair['loss']) or '—'}.")
    line+=["","У первого F остаток исправности в точности равен исходной исправности минус целая часть половины числа ходов. У первого R остаток топлива равен начальному топливу минус число ходов. Эти равенства проверены по каждому заезду. При одном и том же типе запас непосредственно отражает фактическое время подхода.",""]
    pres=joint["paired"]["wave9 -> contact"];line+=table(["Изменение первого контакта относительно W9","Карт","Приобретения","Потери"],
        [[k,sum(u.values()),u.get("gain",0),u.get("loss",0)] for k,u in pres["contact_changes"].items()])
    line+=table(["Срок при том же типе, любой адрес","Карт","Приобретения","Потери"],
        [[k,sum(u.values()),u.get("gain",0),u.get("loss",0)] for k,u in pres["duration_when_same_type"].items()])
    line+=["В counterexamples.json сохранён первый расходящийся физический ход, оба фактических контакта, цена в ходах и запасе, оба терминала для всех пар с различными действиями относительно W9, gradient и older-nearest. В первичных журналах есть также карты с полностью совпадающими действиями.","",
      "## Учебные физические развилки",""]
    rs=[]
    for split,a in audits.items():
        t=a["totals"];q=a["extra_over_same_site_oracle"];rs.append([split,t["maps"],t["forks"],t["branches"],t["first_contact_actions"],
          a["types"].get("F",0),a["types"].get("R",0),a["types"].get("SUCCESS",0),a["types"].get("EMPTY",0),a["types"].get("BROKEN",0),a["types"].get("LIMIT",0),f"{q['p50']:.0f}/{q['p90']:.0f}/{q['p99']:.0f}/{q['max']}"])
    line+=table(["Источник","Карт","Развилок","Действий-сестёр","Ходов до контакта/терминала","F","R","Выход без сервиса","Топливо исчерпано","Поломка","Лимит","Лишние ходы к тому же адресу p50/p90/p99/max"],rs)
    line+=["Кратчайшее расстояние до фактически посещённого адреса определяется после того же первого действия и без промежуточного физического контакта с иной станцией. Это нижняя граница пути. Длина в целевой метке получена из реальных шагов W9. Помимо типа и адреса сохранены длина, оба конечных запаса, запас непополняемого ресурса, порог существования дальнейшего допустимого пути и исход ветви.",""]
    line+=table(["Источник","Строго упорядоченных пар по истинному градиенту","Лучший градиент потерял достижимость","Лучший градиент спас достижимость","Лучший градиент на ≥2 хода позже к тому же адресу","Пар с тем же адресом"],
        [[k,a["comparison"].get("gradient_ordered_pairs",0),a["comparison"].get("better_gradient_worse_viability",0),a["comparison"].get("better_gradient_better_viability",0),
          a["comparison"].get("better_gradient_same_site_at_least_2_later",0),a["comparison"].get("same_site_pairs",0)] for k,a in audits.items()])
    line+=["Градиент в этой таблице относится к ближайшей станции исходного типа генератора. В архивных 600 картах известен также настоящий терминал каждой ветви. Для остальных карт измерено движение до первого контакта или раннего терминала. Достижимость финиша из состоявшегося контакта вычислена отдельно по полной учебной геометрии. Полные ветви и отрицательные случаи сохранены.","",
      "## Что объясняют фактические контакты в полностью записанном архиве",""]
    line+=table(["Выбор действия после раскрытия учебного результата","Победивших продолжений","К прежнему действию W9","Смен действий"],
       [[k,s["chosen_wins"],f"+{s.get('gains',0)}/−{s.get('losses',0)}",s.get("switched",0)] for k,s in archive["strategies"].items()])
    line+=table(["Как изменился первый контакт при выборе по его истинной цене","Приобретения","Потери"],
        [[k,x.get("gain",0),x.get("loss",0)] for k,x in mech["by_strategy"]["real-contact-value"].items() if x.get("gain",0) or x.get("loss",0)])
    same=mech["identical_contacts"]
    line+=[f"В {same.get('pairs_with_identical_contact_site_time_and_stocks',0)} парах действий станция, момент контакта и оба запаса совпали. В {same.get('opposite_terminal_success',0)} таких парах дальнейший W9 имел противоположный полный исход. Для {len(mech['successful_alternative_missed_by_true_contact_value'])} развилок сохранены успешные альтернативы, пропущенные даже выбором по истинной цене контакта.","",
      "Каждая строка сравнивает один ход на уже достигнутой учебной развилке с одинаковым дальнейшим W9. Несколько развилок могут относиться к одной карте. При равных значениях сохранён исходный ход W9. Эти диагностические стратегии не входят в рабочий контроллер.","",
        "## Прогноз на 240 отложенных учебных геометриях",""]
    follow=read("identical-contact-followups.json");fc=follow["counts"]
    line[-2:-2]=[f"В {fc['different_memory']}/{follow['n']} парах с одинаковой первой станцией, временем и ресурсами и разным терминалом уже по прибытии различалась штатная карта памяти. Последнее движение различалось в {fc['different_last_move']} парах, предыдущие показания датчиков — в {fc['different_previous_readings']}, следующий ход W9 — в {fc['different_next_action']}. В identical-contact-followups.json сохранены изменившиеся клетки и последующие фактические контакты. Эти сопутствующие различия не позволяют отделить эффект каждого входа.",""]
    pr=v["summary"];times=v["pairwise_time"]
    line+=table(["Мера","Значение"],[
        ["Легальных действий",pr["n"]],["Точность первого типа/терминала",f"{100*pr['first_outcome_accuracy']:.1f}%"],
        ["Точность адреса при физическом контакте",f"{100*pr['actual_site_accuracy']:.1f}%"],
        ["Средняя абсолютная ошибка времени подхода при контакте, ходов",f"{pr['contact_time_mae']:.2f}"],
        ["Средняя абсолютная ошибка остатка, запас топлива либо удвоенная исправность",f"{pr['nonrenewed_stock_mae_ticks']:.2f}"],
        ["Ошибка Брайера для дальнейшей достижимости",f"{pr['viability_brier']:.3f}"],
        ["Верный порядок времени при том же адресе и разнице ≥2 ходов",pct(times.get("correct_time_order",0),times.get("same_site_different_time_pairs",0))]])
    line+=table(["Истинный ранний исход","Действий","Правильно распознан","Ошибка времени до контакта или терминала, ходов"],
        [[k,o["n"],f"{100*o['first_outcome_accuracy']:.1f}%",f"{o['actual_time_mae']:.2f}"] for k,o in v["by_realised_first_kind"].items()])
    line+=table(["Выбор по публичным оценкам, затем W9","Изменено первых ходов","Достигнут сервис","Финиш физически достижим","Приобретено/потеряно по достижимости"],
        [[k,c["relative_to_W9_changed"],c["contact"],c["viable"],f"+{c['viable_gain_vs_W9']}/−{c['viable_loss_vs_W9']}"] for k,c in v["ordinary_choices"].items()])
    line+=[f"Во второй таблице каждая из 968 развилок оценена одним выбранным действием и одинаковым реальным дальнейшим W9. Публичное условие вмешательства выполнялось на {v['ordinary_active_forks']} развилках. same-contact-weights-gradient-output использует те же две контактные сети и те же параметры вмешательства, но выбирает по выходам градиента. Этот контроль показывает, как меняется выбор при смене выходного сигнала одной и той же модели.",""]
    held=read("held-conditional-accuracy.json")["metrics"]["first_certified_suffix_per_map"]
    line+=[f"На двух свежих сотнях для каждой карты отдельно взято первое реальное действие contact, после которого дальнейшие ходы до обслуживания или терминала совпали с W9. На этих {held['n']} примерах точность прогноза первого типа или терминала составила {100*held['kind_accuracy']:.1f}%, абсолютная ошибка времени — {held['time_mae']:.2f} хода, ошибка оставшегося ресурса при контакте — {held['nonrenewed_mae_ticks']:.2f} в единицах топлива или удвоенной исправности. Для каждого фактического шага доступны все восемь прогнозов в held-public-forecasts.json.gz.",""]
    divergences=read("held-first-overrides.json")
    line+=[f"На {divergences['n']} картах зафиксирован первый расходящийся ход модели и W9. Для каждой карты в held-first-overrides.json сопоставлены прогнозы обоих действий, поездки обоих контроллеров, тип, срок, запас и итог. На {divergences['both_real_arms_follow_W9_after_choice']} таких картах оба реальных продолжения после расходящегося хода в точности соответствовали условию прогноза до контакта.",""]
    scale=read("matched-scale-comparison.json")
    line+=table(["Одна сеть, одинаковые seed и 2 300 обновлений","Точность типа","Ошибка времени, ходов","Брайер достижимости","Порядок времени, тот же адрес"],
        [[label,f"{100*scale[k]['first_kind_accuracy']:.1f}%",f"{scale[k]['time_mae']:.2f}",f"{scale[k]['viability_brier']:.3f}",
          pct(*scale[k]["ordered_time_pairs"])] for k,label in (("archive","600 архивных карт"),("enlarged","3 000 карт после новых поездок"))])
    line+=["validation-forecasts.json содержит оценки по каждой геометрии и каждому истинному типу, матрицу ошибок и интервалы калибровки. В validation-forecasts.npz сохранены прогнозы и истинные исходы допустимых действий. Две сети оценивают тип и адрес контакта, действительное время, запас и его пороги, жизнеспособность и разницу полезности между соседними ходами. На архивных ветвях имеется дополнительная метка конечного успеха. Разброс двух сетей учитывается в правиле выбора.","",
       "## Протокол и воспроизводимость","",
       f"Исходные строки spatial/large[0:600] привязаны к полным первоначальным и ранним архивным развилкам. Новые ветви записаны на spatial/large[600:3000], для выбора эпохи и проверки прогнозов взяты отдельно [3000:3240]. Публичное представление унаследовано от ранее замороженной модели станций, которая использовала spatial/large. На свежей сотне seed 891131703 выбирались конфигурации {freeze['winners']}. Обе конечные сотни заранее сбалансированы по 25 карт каждого уровня. В объединении исключений {e['union']} уникальных отпечатков, включая 18 800 базовых геометрий, 18 576 синтетических геометрий и дополнительные банки.","",
       f"Независимая реализация движения проверила {joint['physical_actions_independently_replayed']:,} шагов полных отложенных поездок и все записанные учебные ветви. Опубликованный вход отдельно прошёл {pkg['physical_episodes']} контрольных поездок и {pkg['physical_actions']:,} шагов. Повтор исходного генератора восстановил все 300 свежих карт. При каждом последующем ходе после состоявшегося контакта проверялось равенство восьми оценок исходной волне 9.","",
       f"SHA-256 рабочего seal.json — `{sha(HERE/'seal.json')}`. До обучения и просмотра исходов подбора сохранены три последовательные регистрации. Вторая закрепила каждый старт из A в собственном симуляторе. Третья закрепила у time-only два слагаемых — вероятность дойти до контакта или выхода и прогноз фактической длительности. У контроля type-only та же базовая вероятность, а второе слагаемое оценивает тип контакта. Сетка отбора основных моделей и критерии выбора совпадают во всех регистрациях.","",
       "Для воспроизведения используйте Python окружения Diplom и сохранённые карты из all-study-maps.zip. Из корня лаборатории запускайте скрипты из projects/diplom-rl90-contact/contact-values. Банки и их отпечатки проверяют contact_banks.py и exclusion_audit.py. Физические учебные записи создаёт contact_data.py, их проверяют contact_audit.py archived fit validation и verify_contact.py training. Архивные сравнения воспроизводят archive_oracles.py и archive_identical.py. Для обучения выполните contact_scale.py archived, fit_contact.py, затем contact_scale.py enlarged. Для измерений выполните contact_trials.py register pick freeze, publish_contact.py freeze, contact_trials.py hold-1 hold-2, contact_assess.py forecasts totals, held_forecasts.py и verify_contact.py installed. Пакет создают package_contact.py и prepare_submission.py. Контрольные суммы всех материалов приведены в artifact-index.json.",""]
    write_text(HERE/"report.md","\n".join(line))

def raw_evidence():
    archives=[]
    assert len(list((HERE/"branches").glob("*.json")))==130
    data=HERE/"branches"
    for ext,name in (("json","sibling-contact-trips.zip"),("npz","sibling-public-features.zip")):
        mkdirzip(name,[(p,p.name) for p in sorted(data.glob("*."+ext))]);archives.append(name)
    name="archived-complete-actions.zip";target=HERE/name
    if not target.exists():
        with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for tag,old in (("initial","initial-branch-trips.zip"),("early","early-physical-trips.zip")):
                with zipfile.ZipFile(OLD/old) as source:
                    for member in sorted(k for k in source.namelist() if k.endswith(".json")):z.writestr(tag+"/"+member,source.read(member))
    with zipfile.ZipFile(target) as z:assert len(z.namelist())==1200 and z.testzip() is None
    archives.append(name);name="all-study-maps.zip";target=HERE/name
    if not target.exists():
        with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for s in ("archived","fit","validation","pick","hold-1","hold-2"):
                z.writestr(s+".jsonl",b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in rows(s)))
    with zipfile.ZipFile(target) as z:assert len(z.namelist())==6 and z.testzip() is None
    archives.append(name)
    return archives

def main():
    import torch
    f=read("freeze.json");formal=read("seal.json")
    grad=dict(formal);grad["weights"]="gradient-frozen.pt";grad["files"]={k:h for k,h in formal["files"].items() if k!=formal["weights"]}
    grad["files"][grad["weights"]]=sha(HERE/grad["weights"]);put(HERE/"gradient-control-seal.json",grad)
    src=[LARGE,Path(GEN.__file__),RUN/"wave9/seal.json",RUN/"witness/specific-stations/seal.json",RUN/"witness/specific-stations/nearest-control-seal.json",
         RUN/"margins/arrival-margin/margin_teacher.cpp",RUN/"margins/arrival-margin/margin_teacher.dll",DIP/"maze/grid.py",DIP/"maze/environment.py"]
    put(HERE/"source-provenance.json",dict(originals={p.relative_to(DIP).as_posix():sha(p) for p in src},
        old_archives={p:sha(OLD/p) for p in ("early-physical-trips.zip","initial-branch-trips.zip")},
        torch=str(torch.__version__),python=sys.version,numpy=np.__version__,hardwares=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        scope="Only geometry fingerprints were read from the closed inventories. Historical physical outcomes used for training came from the two specified training archives on 600 spatial/large geometries."))
    combined=read("combined-physical.json");put(HERE/"counterexamples.json",combined["cases"]);report()
    archives=[]
    for split in ("pick","hold-1","hold-2"):
        name=split+"-physical-trips.zip";mkdirzip(name,[(p,p.name) for p in sorted((HERE/split).glob("*.json"))]);archives.append(name)
    archives.extend(raw_evidence())
    scripts=sorted(p.name for p in HERE.glob("*.py"))
    mkdirzip("implementation.zip",[(HERE/n,n) for n in scripts]);archives.append("implementation.zip")
    files=set(scripts)|{"report.md","source-provenance.json","counterexamples.json","gradient-control-seal.json","seal.json","freeze.json",
        "pick-plan.json","pick-plan-original.json","pick-plan-separated-trips.json","bank-registration.json","exclusion-audit.json","fit-report.json","package-check.json",
        "archived-branch-audit.json","fit-branch-audit.json","validation-branch-audit.json","archived-endpoint-comparison.json","archived-contact-mechanisms.json",
        "validation-forecasts.json","validation-forecasts.npz","label-volume-design.json","matched-scale-comparison.json",
        "official-training-replay.json","hold-1-physical.json","hold-2-physical.json","combined-physical.json",
        "held-public-forecasts.json.gz","held-conditional-accuracy.json","held-first-overrides.json","identical-contact-followups.json",
        "hold-1-primary-replay.json","hold-2-primary-replay.json","handoff-provenance.json"}
    files.update(p.name for pat in ("*.pt","*-fit.json","*-maps.jsonl") for p in HERE.glob(pat))
    fmeta=lambda k:dict(bytes=(HERE/k).stat().st_size,sha256=sha(HERE/k))
    put(HERE/"artifact-index.json",dict(files={n:fmeta(n) for n in sorted(files)},archives={n:fmeta(n) for n in sorted(archives)}))
if __name__=="__main__":
    if sys.argv[1:]==["raw"]:print(raw_evidence(),flush=True)
    else:main()
