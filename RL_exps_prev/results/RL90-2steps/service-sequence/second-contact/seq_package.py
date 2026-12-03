"""Complete raw evidence, confidence-controlled ablations, readable results and checksummed provenance."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import zipfile
from seq_banks import HERE,DIP,RUN,CONTACT,LARGE,GEN,SEEDS,RANGES,EXTRA,rows,put,sha
def read(n):return json.loads((HERE/n).read_bytes())
def write(n,text):
    f=HERE/n;b=text.encode()
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)
def compress(n,paths):
    f=HERE/n
    if not f.exists():
        tmp=f.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p,member in paths:z.write(p,member)
        tmp.rename(f)
    with zipfile.ZipFile(f) as z:assert len(z.namelist())==len(paths) and z.testzip() is None
def raw():
    b=HERE/"branches";traces=sorted(b.glob("*.json"));assert len(traces)==220
    compress("all-sibling-trips.zip",[(f,f.name) for f in traces])
    compress("all-public-action-tensors.zip",[(f.with_suffix(".npz"),f.stem+".npz") for f in traces])
    name=HERE/"geometry-banks.zip"
    if not name.exists():
        with zipfile.ZipFile(name,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for s in (*RANGES,*EXTRA,*SEEDS):
                z.writestr(s+".jsonl",b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in rows(s)))
    with zipfile.ZipFile(name) as z:assert len(z.namelist())==8 and z.testzip() is None
def table(header,body):
    return ["| "+" | ".join(header)+" |","|"+"---|"*len(header),*["| "+" | ".join(map(str,r))+" |" for r in body],""]
def fmt(n):return f"{n:,}".replace(","," ")
def costs(audits):
    import torch
    from seq_policy import SequenceNet
    vals={}
    prefix=HERE/"branches"
    def interval(files):
        ts=[f.stat().st_mtime for f in files]
        return dict(first_written_utc=datetime.fromtimestamp(min(ts),timezone.utc).isoformat(),last_written_utc=datetime.fromtimestamp(max(ts),timezone.utc).isoformat(),
                    seconds_between_first_and_last_output=max(ts)-min(ts))
    frozen=read("freeze.json");fit=read("fit.json");span=[HERE/v["weights"] for v in fit["models"].values()]+[HERE/"fit.json"]
    vals["durations"]={"branch_writes":interval(list(prefix.glob("*.json"))),"fit_files":interval(span),
                       "pick_writes":interval(list((HERE/"pick").glob("*.json"))),"held_writes":interval(list((HERE/"hold-1").glob("*.json"))+list((HERE/"hold-2").glob("*.json")))}
    model=SequenceNet(330);vals["parameters_per_seed"]=sum(x.numel() for x in model.parameters());vals["seeds_per_horizon"]=2
    vals["updates_per_horizon"]=fit["steps"]*2;vals["torch"]=str(torch.__version__);vals["gpu_used"]=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    vals["sibling_steps_by_split"]={k:sum(v["totals"].get("steps/"+p,0) for p in ("pre","F","R")) for k,v in audits.items()}
    baseline=Counter();reused=Counter();forced=0
    for path in sorted(prefix.glob("*.json")):
        split=path.stem.rsplit("-",1)[0]
        for case in json.loads(path.read_bytes())["maps"]:
            baseline[split]+=len(case["baseline"])//2
            for state in case["states"]:
                for a,r in state["actions"].items():
                    forced+=1
                    if split.startswith("archive") and state["prior"] is None:reused["archived_pre_service_suffix_actions"]+=r["long"]["length"]-1
                    elif int(a)==state["W9"]:reused["ordinary_recorded_baseline_suffix_actions"]+=r["long"]["length"]-1
    vals["baseline_setup_steps_by_split"]=baseline;vals["forced_first_actions"]=forced;vals["recorded_suffix_action_reuse"]=reused
    vals["all_physical_training_and_validation_transitions"]=sum(baseline.values())+sum(vals["sibling_steps_by_split"].values())
    picksteps=0
    for p in (HERE/"pick").glob("*.json"):picksteps+=sum(v["steps"] for v in json.loads(p.read_bytes())["arms"].values())
    vals["pick_episodes"]=len(frozen["table"])*100;vals["pick_steps"]=picksteps;vals["held_episodes"]=len(read("both-physical.json")["arms"])*200
    vals["held_steps"]=read("both-physical.json")["steps"];vals["training_maps"]=fit["fit"]["n"];vals["validation_maps"]=fit["validation"]["n"]
    put(HERE/"costs.json",vals)
def report(audits):
    both=read("both-physical.json");holds=[read(n+"-physical.json") for n in ("hold-1","hold-2")];fit=read("fit.json");freeze=read("freeze.json")
    val=read("validation-forecasts.json");cost=read("costs.json");reg=read("bank-registration.json");pair=both["paired"]
    main=both["arms"]["long"];wins=lambda d,k:d["arms"][k]["outcomes"].get("SUCCESS",0)
    counts=lambda k:tuple(wins(d,k) for d in holds)
    g,l=(len(pair["contact -> long"][k]) for k in ("gain","loss"));gw,lw=(len(pair["W9 -> long"][k]) for k in ("gain","loss"))
    line=["# От первого контакта до станции противоположного типа","",
        f"Длинная модель достигла финиша на {counts('long')[0]}/100 и {counts('long')[1]}/100 новых карт. Короткая модель завершила {counts('short')[0]} и {counts('short')[1]}, прежняя модель контакта — {counts('contact')[0]} и {counts('contact')[1]}, W9 — {counts('W9')[0]} и {counts('W9')[1]}. Соотношение приобретённых и потерянных успехов составило +{g}/−{l} относительно прежней контактной модели и +{gw}/−{lw} относительно W9.","",
        f"Обе сети подбирались по полным обычным поездкам между A и терминалом на отдельной сотне 891136803. Проект заранее назначил длинную модель основной. Сохранены две заранее указанные отложенные сотни и исходная заморозка `{sha(HERE/'seal.json')}`.","",
        "## Полные поездки на новых геометриях",""]
    above=sum(x>=90 for x in counts("long"))
    threshold=("Обе сотни дали менее 90 финишей." if above==0 else "Порог 90 финишей достигнут на одной сотне." if above==1 else "Порог 90 финишей достигнут на обеих сотнях.")
    line[4:4]=[f"{threshold} Суммарная разность числа финишей длинной и короткой моделей равна {wins(both,'long')-wins(both,'short'):+d}. При одинаковых параметрах вмешательства она равна {wins(both,'long')-wins(both,'short-fixed'):+d}.",""]
    ans=[]
    for k in both["arms"]:
        pairs=[d["paired"].get("contact -> "+k,{"gain":[],"loss":[]}) for d in holds]
        paths=both["arms"][k]["second"]
        ans.append([k,*counts(k),*[f"+{len(p['gain'])}/−{len(p['loss'])}" for p in pairs],
                    paths.get("F",0)+paths.get("R",0),both["arms"][k]["first"].get("-",0)])
    line+=table(["Политика","891136801, из 100","891136802, из 100","К прежней на 801","К прежней на 802","Достигла обоих типов, из 200","Без первого сервиса"],ans)
    line+=table(["Политика","Средний срок первого контакта, ходов от A","Средний срок противоположного контакта от A","Средняя длина между контактами"],
        [[k,*[f"{o['mean_'+field]:.2f}" if o["mean_"+field] is not None else "—" for field in ("first_steps","second_steps","interservice_steps")]]
         for k,o in both["arms"].items()])
    line+=["Средние сроки рассчитаны только по фактически достигнутым событиям. Число карт в этих группах приведено в предыдущей таблице.",""]
    paths=[]
    for k in ("W9","contact","short","short-fixed","long"):
        v=both["arms"][k]["service_path"]
        paths.append([k,v.get("F/R",0),v.get("R/F",0),sum(v.get("F/"+x,0) for x in ("EMPTY","BROKEN","LIMIT")),
                      sum(v.get("R/"+x,0) for x in ("EMPTY","BROKEN","LIMIT")),v.get("F/SUCCESS",0)+v.get("R/SUCCESS",0)])
    line+=table(["Политика","F, затем R","R, затем F","Гибель/лимит после F до R","Гибель/лимит после R до F","Выход после одного типа"],paths)
    pick=freeze["table"];chosen=freeze["winners"];lh=pick["long-"+chosen["long"]];sh=pick["short-"+chosen["short"]]
    line+=[f"На сотне подбора длинный горизонт выбрал {chosen['long']} с {lh['wins']}/100 и {lh['changes']} изменениями относительно прежней контактной модели. Короткий выбрал {chosen['short']} с {sh['wins']}/100 и {sh['changes']} изменениями. На тех же стартах прежняя модель завершила {pick['contact']['wins']} поездок, W9 — {pick['W9']['wins']}. Результаты всех восьми вариантов каждой модели сохранены в freeze.json.",""]
    line+=["short и long имеют одинаковые параметры сети, две парные инициализации, батчи, число обновлений и сетку отбора. Короткая метка доступна до первого сервиса. На состояниях после него короткая модель получает общую для обеих моделей вспомогательную цель восстановления базового действия. Длинная получает фактический исход до противоположного типа, финиша или исчерпания. У long и short собственные победители отбора, short-fixed использует пороги long. У long-pre и long-post фиксированы те же веса и пороги, вмешательство ограничено публичным признаком фазы.",""]
    if chosen["long"]=="post-R":
        a=pair["contact -> long-pre"]["identical_actions"];b=pair["long-post -> long"]["identical_actions"]
        assert a==b==both["n"]
        line+=[f"Выбранная конфигурация post-R позволяет вмешательство только по публичному признаку R, когда признак F ещё отсутствует. У long-pre последовательности движений совпали с прежней контактной на всех {a} картах, у long-post с основной длинной политикой — на всех {b}. Эти две проверки показывают, в какой наблюдаемой фазе работала выбранная поправка.",""]
    masked=read("mask-invariance.json")
    line+=[f"Проверка маски обнаружила {fmt(masked['post_first_legal_rows_censored'])} допустимых тренировочных ходов после первого сервиса с закрытой короткой меткой. На отдельном батче из {masked['batch']} состояний подмена всех длинных меток сохранила значение короткой функции потерь и побитово каждый градиент. Длинная функция потерь и градиенты изменились. Для двух горизонтов совпали хеши последовательности всех батчей каждого seed.",""]
    line+=["До запуска основного обучения и поездок подбора внесены две зафиксированные поправки. В учебной выборке из 1 825 ветвей 575 конечных запасов превышали 135 топливных ходов, поэтому для обеих моделей верхняя отсечка снята и сохранён весь фактический диапазон. На 500 архивных картах нашлось 224 пары действий с разной выживаемостью после R и семь после F. В одинаковую сетку добавлены два режима, использующие публичное покрытие окрестности R. Первоначальная регистрация и обе последующие версии присутствуют в комплекте.",""]
    for k in ("W9","contact","short","short-fixed"):
        pr=pair[k+" -> long"];line.append(f"- Длинная модель относительно {k} дала +{len(pr['gain'])}/−{len(pr['loss'])}, точный двусторонний критерий Мак-Немара p = {pr['exact_mcnemar']:.3f}. Приобретены {', '.join(pr['gain']) or '—'}. Потеряны {', '.join(pr['loss']) or '—'}.")
    line+=["","## В какой момент менялось движение",""]
    rr=[]
    for k in ("contact","short","short-fixed"):
        pr=pair[k+" -> long"]
        for phase,n in pr["first_divergence"].items():
            rr.append([k,phase,sum(n.values()),n.get("gain",0),n.get("loss",0)])
    line+=table(["С чем сравнивается long","Настоящая фаза первого расхождения","Карт","Приобретений","Потерь"],rr)
    line+=table(["Как изменился контакт относительно прежней модели","Первый или противоположный","Приобретений","Потерь"],
        [[tag,phase,v.get("gain",0),v.get("loss",0)] for field,phase in (("first_contact","первый"),("opposite_contact","противоположный")) for tag,v in pair["contact -> long"][field].items() if v.get("gain") or v.get("loss")])
    selected_cases=[v for v in both["cases"] if v["base"]=="contact" and v["result"] in ("gain","loss")]
    divergence_predictions={v["name"]:v for v in read("first-divergence-forecasts.json")["cases"]}
    for ex in selected_cases:
        old=ex["reference"];changed=ex["candidate"];at=ex["divergence"];f=changed["first"]
        def next_label(tr):
            hit=tr["second"]
            return (f"{hit['kind']} на ходу {hit['step']}" if hit else f"терминал {tr['status']} на ходу {tr['steps']}")
        line.append(f"- {ex['name']}. Первое расхождение произошло на ходу {at['step']} при топливе {at['fuel']} и исправности {at['health']}. Первый сервис длинной модели — {f['kind']} на ходу {f['step']}. Прежняя политика получила {next_label(old)} и исход {old['status']}. Длинная получила {next_label(changed)} и исход {changed['status']}.")
        b,c=divergence_predictions[ex["name"]]["measured"]
        tail=("Дальнейшие ходы обеих политик совпали с W9." if b["actual_continuation_matches_W9"] and c["actual_continuation_matches_W9"] else
              "Прежняя политика дальше следовала W9. У длинной затем было ещё одно или несколько вмешательств." if b["actual_continuation_matches_W9"] else
              "Соответствие последующих действий условию W9 указано отдельно для каждой ветви в first-divergence-forecasts.json.")
        line.append(f"  Вероятность дойти до противоположного сервиса или финиша модель оценила в {b['predicted_reach']:.3f} для прежнего действия и в {c['predicted_reach']:.3f} для выбранного. Оценки времени — {b['predicted_time']:.1f} и {c['predicted_time']:.1f} хода соответственно. {tail}")
    line+=[""]
    line+=["Публичная фаза определяется по открытым девяти клеткам вокруг хотя бы одной станции каждого типа. В оперативной памяти политики хранятся только предыдущие реальные показания F и R. Для приведённого разбора фаза определялась отдельно по уже состоявшимся физическим контактам. Первая развилка и обе последовательности обслуживания по всем изменившимся маршрутам сохранены в counterexamples.json.","","## Учебные поездки и ценность второго наблюдаемого события",""]
    data=[]
    for s,a in audits.items():
        n=a["totals"];data.append([s,n["maps"],*[f"{n.get('forks/'+p,0)} / {n.get('branches/'+p,0)}" for p in ("pre","F","R")],
              n.get("good_first_lost_before_opposite",0),a["pairwise"].get("post_fork_sibling_contrasts_F",0),a["pairwise"].get("post_fork_sibling_contrasts_R",0)])
    line+=table(["Раздел","Карт","До сервиса, развилки / ходы","После F","После R","Успешный первый контакт, затем гибель","Смешанные пары после F","Смешанные пары после R"],data)
    line+=["В каждой строке состояния все допустимые первые ходы проверены в физике. После вынужденного хода обычный W9 ведёт до первого другого типа, финиша или смерти. Повторная заправка после F или повторный ремонт после R не обрывают ветвь. Для каждой сохранены все ходы и контакты, оба запаса и действительное время. У короткого горизонта после уже достигнутого первого сервиса метки движения закрыты.",""]
    facts=Counter();long_mixed=Counter()
    for s,a in audits.items():
        facts.update(a["pairwise"]);long_mixed.update(a["totals"])
    line+=[f"Среди {fmt(facts['strict_short_value_pairs'])} пар с различной истинной короткой ценой более выгодная короткая оценка {fmt(facts['better_short_loses_long'])} раз выбрала ветвь с потерей следующего обслуживания или выхода, {fmt(facts['better_short_gains_long'])} раз — выигравшую ветвь. Для {fmt(facts['identical_first'])} пар совпали первая станция, её точный адрес, время, оба запаса и статус. В {fmt(facts['identical_first_opposite_long'])} из них достижение противоположной станции или финиша всё равно различалось. Идентификаторы таких примеров находятся в файлах аудита каждого раздела.",""]
    for s in ("archive-fit","archive-val"):
        x=audits[s]["archived_real_terminal"];line.append(f"- На {x['W9']['forks']} реальных архивных развилках {s} обычный W9 в полном продолжении дал {x['W9']['success']} финишей. Выбор по раскрытому короткому исходу дал {x['short']['success']}, по раскрытому длинному — {x['long']['success']}. Несколько развилок могут принадлежать одной карте.")
    oracle={}
    for a in audits.values():
        for k,v in a["oracle_choices"].items():oracle.setdefault(k,Counter()).update(v)
    line+=[""]
    line+=table(["Настоящая фаза","Развилок","Дошли до противоположного типа/выхода с W9","При выборе по короткому исходу","При выборе по длинному исходу","Длинная к W9"],
        [[ph,oracle[ph+"/W9"]["forks"],oracle[ph+"/W9"]["reaches_long"],oracle[ph+"/short"]["reaches_long"],oracle[ph+"/long"]["reaches_long"],
          f"+{oracle[ph+'/long']['gains_vs_W9']}/−{oracle[ph+'/long']['losses_vs_W9']}"] for ph in ("pre","F","R")])
    line+=["Эта таблица использует раскрытые физические исходы только на учебных и внутренних валидационных ветвях. При равной цене сохраняется исходный ход W9. После первого сервиса выбор по короткому исходу оставляет исходный ход, поскольку его измерение уже закончилось.",""]
    room=read("single-intervention-headroom.json")["splits"]
    first_dead=sum(v["counts"].get("first_contact_and_terminal_same_step",0) for v in room.values())
    opposite_dead=sum(v["counts"].get("opposite_contact_and_terminal_same_step",0) for v in room.values())
    line+=[f"Если станция пополнила один ресурс в тот же ход, когда исчерпался другой, записаны и физический контакт, и терминальный статус. Оценка успешного достижения для обучения требует продолжения движения либо финиша. На всех учебных и внутренних картах совпадение с гибелью в тот же ход наблюдалось {first_dead} раз у первого контакта и {opposite_dead} раз у противоположного.",""]
    line+=table(["Раздел","Карт","W9 достигла противоположной станции/выхода","Карт с возможностью спасти одну ошибку W9","С опасной альтернативой на успешном пути W9"],
        [[s,x["counts"]["maps"],x["counts"]["baseline_reached_long"],x["counts"]["maps_with_rescuable_long_failure"],x["counts"]["maps_with_at_least_one_damaging_option"]] for s,x in room.items()])
    line+=["Каждая карта здесь считается один раз. При ретроспективном выборе разрешено заменить один ход на любой исследованной развилке штатной траектории и продолжить движение с W9 до события. Возможность вмешаться в нескольких местах одной карты не увеличивает число спасаемых карт. В single-intervention-headroom.json перечислены геометрии и фазы, где это возможно.",""]
    line+=["","## Точность прогнозов и цена измерения",""]
    metrics=val["metrics"];acc=[]
    for h in ("short","long"):
        for phase in ("pre","post-F","post-R"):
            k=h+" vs "+h+"/"+phase
            if k not in metrics:continue
            m=metrics[k];acc.append([h,phase,m["n"],f"{100*m['event_accuracy']:.1f}%",f"{m['time_mae']:.2f}",
                                 f"{m['reach_brier']:.3f}",f"{m['opposite_or_first_resource_mae_ticks']:.2f}"])
    line+=table(["Горизонт","Физическая фаза","Действий","Точность типа или терминала","Ошибка срока, ходов","Брайер достижения","Ошибка запаса, топливные ходы"],acc)
    line+=["У F нормированный остаток равен удвоенной исправности, у R — топливу. Истинные значения обоих счётчиков сохранены отдельно в исходных записях. Период списания исправности равен двум ходам.",""]
    order=val["opposite_survival_order"];actions=val["matched_real_action_decisions"]
    line+=table(["Фаза","Пары с противоположной дальнейшей выживаемостью","Короткая выбрала больший прогноз у успешного движения","Длинная выбрала больший прогноз у успешного движения","Изменено ходов long к прежней модели","Из них выиграно/потеряно по достижению"],
        [[phase,order["long/"+phase]["opposite_reach_pairs"],order["short/"+phase]["ranked_survivor_correct"],order["long/"+phase]["ranked_survivor_correct"],
            actions["long/"+phase]["different_to_contact"],f"+{actions['long/'+phase]['gains_to_contact']}/−{actions['long/'+phase]['losses_to_contact']}"] for phase in ("pre","post-F","post-R")])
    held=Counter();agg={}
    for s in ("hold-1","hold-2"):
        ob=read(s+"-conditional-forecasts.json")
        for k,v in ob["measures"].items():agg.setdefault(k,Counter()).update(v)
    cert=[]
    for k,c in agg.items():
        if "one_per_map" in k:
            cert.append([k,c["n"],f"{100*c['correct']/c['n']:.1f}%",f"{c['time_error']/c['n']:.2f}",f"{c['reach_squared_error']/c['n']:.3f}"])
    line+=table(["Прогноз на фактической поездке длинной модели","Карт с подходящим шагом","Точность","Ошибка срока","Брайер"],cert)
    line+=["Прогноз отдельного действия относится к последующему штатному W9. В полном заезде длинная политика может изменить несколько решений подряд. В последней таблице для каждой карты и фазы взят первый шаг, после которого все реальные действия до оцениваемого события совпали с W9. Контрольные исходы на этих траекториях не использовались при обучении.",""]
    pfit=fit["fit"];pval=fit["validation"];rv=[read(s+"-official-replay.json") for s in ("hold-1","hold-2")]
    line+=[f"На {pfit['n']} картах fit собрано {fmt(pfit['forks'])} развилок и {fmt(pfit['actions'])} физических ветвей, на {pval['n']} отдельных картах — {fmt(pval['actions'])} действий. Сборщик выполнил {fmt(cost['all_physical_training_and_validation_transitions'])} физических переходов с учётом исходного пути W9 к развилкам. Для каждого горизонта выполнено {fmt(cost['updates_per_horizon'])} обновлений на двух seed, в каждой сети {fmt(cost['parameters_per_seed'])} параметров. Для подбора проведено {fmt(cost['pick_episodes'])} поездок и {fmt(cost['pick_steps'])} физических ходов. Для двух отложенных сотен — {fmt(cost['held_episodes'])} поездок и {fmt(cost['held_steps'])} ходов.","",
        f"Независимый расчёт стен, диагоналей, расхода и последовательности обслуживания проверил все {fmt(both['steps'])} ходов семи политик на отложенных сотнях и каждую сохранённую учебную ветвь. Через опубликованный ABI заново выполнено {sum(r['episodes'] for r in rv)} полных поездок. На всех 200 картах обе модели заново выбрали каждое движение. Все {fmt(sum(r['primary_steps'] for r in rv))} ходов длинной и {fmt(sum(r['short_steps'] for r in rv))} ходов короткой модели совпали с первоначальными журналами.","",
        f"До испытаний исключено {fmt(reg['exclusion_union'])} известных геометрий, сохранены исходная регистрация и дополнение fit. Все три новые сотни воспроизведены генератором. Унаследованная модель первого контакта использовала исходные архивные training-карты. Внутренняя архивная валидация отделена от fit новых голов, унаследованные признаки могли встречать эти геометрии ранее. На двух конечных сотнях совпадений со всеми проверенными исходными геометриями нет.","",
        "В costs.json приведены физические затраты и интервалы между первой и последней записью этапа. Исходники, геометрия, все физические и публичные учебные строки, веса, эталоны, полные отложенные траектории и их повтор перечислены в artifact-index.json. Порядок запуска приведён в reproduce.json.",""]
    write("report.md","\n".join(line))
def main():
    from publish_seq import controls
    from seq_case_forecasts import generate
    controls();raw();generate();audits={s:read(s+"-audit.json") for s in (*RANGES,*EXTRA)};costs(audits)
    both=read("both-physical.json");put(HERE/"counterexamples.json",both["cases"])
    put(HERE/"reproduce.json",dict(workdir="Research Lab root",python=str(DIP/"venv/Scripts/python.exe"),prefix="projects/diplom-rl90-service-sequence/second-contact/",
        stages=["seq_banks.py, seq_banks.py extension","seq_data.py archive-fit@0:500 archive-val@0:100 fresh-fit@0:500 fresh-val@0:100 extended-fit@0:1000",
                "seq_trials.py register (final design; preserve earlier registration receipts)","seq_fit.py","seq_trials.py pick","seq_trials.py freeze",
                "publish_seq.py freeze","seq_trials.py hold-1 and hold-2","seq_audit.py archive-fit archive-val fresh-fit fresh-val extended-fit","seq_forecasts.py",
                "seq_results.py","seq_held_predictions.py hold-1 hold-2","seq_verify.py generators training hold-1 hold-2","seq_headroom.py","seq_mask_check.py","seq_package.py","seq_submit.py","publish_seq.py complete"],
        source_sha256={str(f):sha(f) for f in [LARGE,Path(GEN.__file__),CONTACT/"seal.json",CONTACT/"archived-complete-actions.zip",CONTACT/"contact_audit.py",CONTACT/"contact_data.py",
                    RUN/"wave9/seal.json",DIP/"maze/environment.py",DIP/"maze/memory.py",DIP/"maze/grid.py"]}))
    report(audits)
    for split in ("pick","hold-1","hold-2"):
        compress(split+"-complete-trips.zip",[(f,f.name) for f in sorted((HERE/split).glob("*.json"))])
    compress("implementation.zip",[(f,f.name) for f in sorted(HERE.glob("*.py"))])
    files=sorted(f for f in HERE.iterdir() if f.is_file() and f.suffix in (".py",".pt",".zip",".gz",".json",".jsonl",".npz",".md") and f.name not in ("artifact-index.json","submission.json"))
    put(HERE/"artifact-index.json",dict(files={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files}))
    print("packaged",len(files),flush=True)
if __name__=="__main__":
    if sys.argv[1:]==["raw"]:raw()
    else:main()
