"""Publish deterministic portable archives and the paired native-budget findings."""
import json
import shutil
import zipfile
from pathlib import Path
from banks import HERE,rows,sha,write
from diagnostic_cv import main as run_cv
from fixed_path import main as explicit_fixed_path

FILES=("core.py","controller.py","model.py","neural.py","banks.py","training_order.py","screen.py",
    "collect.py","quantify.py","fit.py","physical.py","freeze.py","ledger.py","audit.py","verify_api.py",
    "diagnostic_cv.py","fixed_path.py","release.py","preregister.md","sampling-amendment.md","screen-plan.md","pick-plan.md","trajectory-reuse.md","budget-cutoff.md",
    "banks.json","training-order.json","final-order.json","feature-schema.json","excluded-before-budget.txt",
    "hold-1.jsonl","hold-2.jsonl","weights.json","model.json","model.json.fit.json","freeze.json",
    "response-surface.json","random48-surface.json","cv-ridge.json","fixed-path.json","audit.json","api-audit.json","cutoff-record.json")

def member(z,name,data):
    info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
    z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)

def main():
    run_cv()
    explicit_fixed_path()
    release=HERE/"release";release.mkdir(exist_ok=True)
    for f in FILES:shutil.copy2(HERE/f,release/f)
    read=lambda f:json.loads((HERE/f).read_bytes())
    fr=read("freeze.json");au=read("audit.json");surface=read("response-surface.json");api=read("api-audit.json")
    cv=read("cv-ridge.json");fit=read("model.json.fit.json");n=surface["counts"]
    q=au["qualified"];winner=fr["winner"];point=fr["families"]["point"]
    modes=list(dict.fromkeys(["wave9",*fr["families"].values(),winner]))
    cases={}
    def val(stage,m):
        z=q[stage]["modes"][m]
        w=q[stage]["pairs"]["wave9/"+m] if m!="wave9" else dict(wins=[],losses=[])
        return f"{z['outcomes'].get('SUCCESS',0)} (+{len(w['wins'])}/−{len(w['losses'])})"
    def pairs(stage,a,b):
        return q[stage]["pairs"][a+"/"+b] if a!=b else dict(wins=[],losses=[])
    for stage in ("hold-1","hold-2"):
        cases[stage]={}
        for m in modes:
            if m=="wave9":continue
            details=[]
            for change in q[stage]["modes"][m]["changes"]:
                log=read(stage+"/"+change["name"]+".json")
                a=change["selected"];b=change["wave9"]
                residual={k:{j:t[j] for j in ("outcome","steps","end","first","both")} for k,t in log["trips"].items() if int(k) in (a,b)}
                details.append(dict(**change,previous=[None,None],chosen_outside_other_sources=a not in log["source_votes"],
                                    predicted=log["predicted"].get(str(a)),futures=residual))
            cases[stage][m]=details
    write(release/"changed-actions.json",cases)
    md=["# Устойчивость первого хода к стартовому запасу","",
        f"Замороженное правило {winner} завершило {val('hold-1',winner)} и {val('hold-2',winner)} поездок из 100 на двух новых учебных сотнях. В скобках показаны новые и потерянные финиши относительно wave9 на тех же картах. Результаты wave9 — {val('hold-1','wave9')} и {val('hold-2','wave9')}. Ни одного изменённого ресурса при этой проверке не было.","",
        "| Кандидат | Подбор, 100 | Первая сотня | Вторая сотня | Изменения первого хода на двух сотнях |",
        "|---|---:|---:|---:|---:|"]
    for m in modes:
        changes=sum(len(q[s]["modes"][m]["changes"]) for s in ("hold-1","hold-2"))
        md.append(f"| {m} | {val('pick',m)} | {val('hold-1',m)} | {val('hold-2',m)} | {changes} |")
    md+=["",f"Только карты, где {winner} изменил первый ход относительно wave9, разложены по совместным финишам ниже.","",
         "| Сотня | Оба финишировали | Спасён финиш | Потерян финиш | Оба остановились | Изменено ходов | Выбрано направление вне голосов трёх предшественников |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for s in ("hold-1","hold-2"):
        changes=cases[s][winner]
        totals=[sum((c["wave9_outcome"]=="SUCCESS",c["outcome"]=="SUCCESS")==pair for c in changes)
                for pair in ((True,True),(False,True),(True,False),(False,False))]
        md.append(f"| {s} | {' | '.join(map(str,totals))} | {len(changes)} | {sum(c['chosen_outside_other_sources'] for c in changes)} |")
    vs=[pairs(s,point,winner) for s in ("hold-1","hold-2")]
    md+=["",f"На отдельной учебной сотне подбора число сравниваемых конфигураций составило {len(fr['pick'])}. Сначала учитывали число финишей, затем меньшее число потерянных финишей wave9, меньшее число изменённых действий и зарегистрированный порядок вариантов. Основной кандидат использует соседние запасы в обучении. Абляцию по одному запасу выбрали независимо по тем же правилам. Результат подбора включает эффект выбора среди нескольких конфигураций."]
    md+=["",f"Сравнение непосредственно с абляцией {point}, обученной на одном штатном запасе, дало +{len(vs[0]['wins'])}/−{len(vs[0]['losses'])} в первой сотне и +{len(vs[1]['wins'])}/−{len(vs[1]['losses'])} во второй. В changed-actions.json сохранены каждый изменённый первый ход, исходные запасы, голоса предшественников, оценка и обе конечные поездки. В raw.zip доступны полные последовательности действий.",
         "","## Реальные изменения запаса","",
         f"Исследованы {n['maps']} учебных геометрий, у {n['eligible']} были как минимум два допустимых первых хода. Размечены {n['observed_stocks']} начальных состояний запаса и {n['trips']} полных терминальных поездок, всего {n['steps']} действий. На каждой карте с развилкой сопоставлены все физически допустимые начальные направления. После первого хода всегда действует один и тот же исходный решатель wave9. Обучающая программа фактически меняет стартовый запас в штатной среде.",
         "","| Ресурс | Сравнения одного действия при соседних запасах | Больший запас вернул финиш | Больший запас потерял финиш | Строгие инверсии двух действий |",
         "|---|---:|---:|---:|---:|"]
    for key,label in (("fuel","Топливо"),("health","Исправность")):
        a=surface["axes"][key]
        md.append(f"| {label} | {a['fixed_action_pairs']} | {a.get('higher_wins',0)} | {a.get('higher_loses',0)} | {a.get('strict_order_reversals',0)} |")
    af=surface["axes"]["fuel"];ah=surface["axes"]["health"]
    control=read("fixed-path.json")["counts"]
    for axis in ("fuel","health"):
        assert control.get(axis+"_positive_replays",0)==surface["axes"][axis].get("higher_loses",0)
    md+=["",f"Для каждой потери при повышении запаса заново исполнили на той же учебной карте успешный маршрут, измеренный при меньшем запасе. Все {sum(control.get(a+'_positive_replays',0) for a in ('fuel','health'))} таких маршрутов физически финишировали и при большем запасе. На {sum(control.get(a+'_pre_service_divergence',0) for a in ('fuel','health'))} ветвях продолжения wave9 разошлись ещё до первой станции. В fixed-path.json сохранены номер первого расхождения, точка, обе дальности, запасы и выходы wave9, а также полностью повторённый маршрут."]
    md+=["",f"Даже лучший выбранный постфактум монотонный порог отдельно для каждого хода и каждой карты ошибается минимум в {af['best_monotone_threshold_errors']} из {af['monotone_values']} измеренных значений для топлива и в {ah['best_monotone_threshold_errors']} из {ah['monotone_values']} для исправности. Эти ошибки рассчитаны по фактическим последовательностям финиша при упорядоченном изменении одного ресурса."]
    md+=["","Измеренный перенос результата с одного соседнего запаса на штатный для каждой величины сдвига показан ниже. Если исход двух ходов при штатном запасе совпал, соседний опыт может их разделить. Строгая инверсия требует противоположного преимущества в обеих парах.","",
        "| Δ топлива | Δ целости | Карт | Изменился финиш того же хода | Все сравнения ходов со штатным исходом | Разделены ничьи | Строгие инверсии | Все сравнения пар направлений |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for shift,part in sorted(surface["by_delta"].items(),key=lambda x:tuple(map(int,x[0].split(",")))):
        if shift=="0,0":continue
        df,dh=shift.split(",")
        md.append(f"| {df} | {dh} | {part['maps']} | {part['changed_fixed_action_outcome']} | {part['fixed_actions']} | {part.get('native_tie_split',0)} | {part.get('strict_reversals',0)} | {part['compared_pairs']} |")
    maps=surface["unique_maps"];native=surface["by_delta"]["0,0"]
    md+=["",f"При штатном запасе по меньшей мере один ход приводил к финишу на {native['any_success']} картах, а исходный ход wave9 — на {native['wave9_success']}. На {maps.get('native_tie_split',0)} картах соседний запас разделил ничью двух действий при штатном запасе. На {maps.get('strict_reversals',0)} картах строгий порядок двух направлений при изменении запаса развернулся относительно штатного. response-surface.json также разделяет закрытие прежних различий, появление новых и смену первоначального решения самой wave9.",
         "","Сравнения группируются по карте. Повторяющиеся направления и соседние ресурсы на одной карте статистически зависимы. Наблюдения в исходной случайной панели и в дополнительно прицельно выбранных слоях следует читать раздельно.","",
         "| Учебный слой | Карты | Полные поездки | Карты с условно разделённой штатной ничьей | Карты с потерей при росте F/H |",
         "|---|---:|---:|---:|---:|"]
    labels={"random":"Случайное начало","public_margin":"По публичным запасам","sensitivity":"По чувствительности wave9","remaining":"Оставшиеся"}
    for tag,b in au["panels"].items():
        g=b["unique_maps"]
        md.append(f"| {labels[tag]} | {b['counts']['maps']} | {b['counts']['trips']} | {g.get('native_tie_split',0)} | {g.get('higher_loses_fuel',0)}/{g.get('higher_loses_health',0)} |")
    for typ,label in (("higher_loses_fuel","топлива"),("higher_loses_health","исправности")):
        ex=surface["examples"].get(typ,[])
        if ex:
            e=ex[0]
            md+=["",f"Контрпример для {label} — {e['name']}. При неизменном первом ходе {e['action']} запас F/H {e['low']} дал финиш за {e['low_steps']} ходов. Из {e['high']} наступил {e['high_outcome']} через {e['high_steps']} ходов. Две записи имеют общий префикс из {e['divergence']} действий. Остальные контрпримеры сохранены поимённо."]
    for axis in ("fuel","health"):
        reversals=surface["examples"].get("adjacent_reversal_"+axis,[])
        if reversals:
            e=reversals[0];a,b=e["actions"]
            if e["low_advantage"]<0:a,b=b,a
            directions=("N","E","S","W","NE","SE","SW","NW")
            md+=["",f"Пример строгой смены порядка — {e['name']}. При F/H {e['low']} финиш достигнут из {directions[a]}, а ход {directions[b]} привёл к отказу. При F/H {e['high']} финиш достигнут из {directions[b]}, а из {directions[a]} получен отказ. Все четыре продолжения исполняла одна wave9."]
    md+=["","## Обучение и пределы проверки","",
         "Point использует терминальные исходы при штатном запасе. Augmented использует каждое сыгранное начальное состояние с истинными ресурсами как отдельный пример. Robust предсказывает ожидаемые выигрыш и потерю одного закреплённого действия относительно того же соперника по соседним измеренным запасам. В этой цели нет условия монотонности. Local переносит измеренные средние по ближайшим публичным снимкам. Critical ограничивает изменения малым запасом до предполагаемой нужной станции. Абсолютные двухслойные модели дополнительно ранжируют ходы, реально закончившиеся по-разному при одном запасе.",
         "",f"На дополнительной четырёхкратной проверке по отпечатку геометрии использована одна и та же линейная модель с порогом 0,055. Для native-only получено +{cv['results']['point/0.055']['wins']}/−{cv['results']['point/0.055']['losses']}, для расширенных меток +{cv['results']['augmented/0.055']['wins']}/−{cv['results']['augmented/0.055']['losses']}, для сглаженных +{cv['results']['robust/0.055']['wins']}/−{cv['results']['robust/0.055']['losses']} относительно wave9. Для оценок использованы реальные записанные финиши каждой допустимой альтернативы. Дополнительная проверка не использовалась для выбора конечного правила.",
         "","Решатель может менять только первое действие. На первом публичном снимке доступны память типов, начальные запасы, обе дальности, положение выхода и станций. Используются также штатные модельные оценки wave9, opening и safe-medium и ранее измеренная граница 2h−f около 26 как один из признаков типа запроса. После первого действия управление всегда возвращается к wave9 с двумя реальными предыдущими дальностями. Идентификатор карты, её скрытая часть и фактические результаты контрфактических поездок недоступны при применении.",
         "",f"До финишей получены две независимые от учебных карт сбалансированные сотни с seed 891129701 и 891129702. Проверено исключение {au['external_geometry_exclusions']} предыдущих геометрий по списку SHA-256 {au['external_geometry_sha']}. Два банка используют тот же генератор по 25 карт H1–H4. Результаты закрытых исторических и центральных сотен в этой работе не открывались.",
         "",f"Независимый регистратор восстановил {au['ledger']['train_trips']} учебных поездок при их фактических изменённых или штатных запасах и {sum(au['ledger'][s+'_distinct_trips'] for s in ('pick','hold-1','hold-2'))} различных оценочных траекторий на штатных ресурсах. При совпадении выбранного первого хода названные политики проходят одну физическую траекторию. Для всех {api['counts']['verified_initials']} отложенных стартов сопоставлены обычный и явный интерфейсы контроллера, а также отдельно проверено {api['counts']['training_wave9_continuation_actions']} последующих действий wave9 на записанных контрфактических запасах.",
         "","## Воспроизведение","",
         "Используйте Python из среды Diplom и DIPLOM_ROOT. `controller.load().scores(view)` возвращает восемь оценок в порядке Move. Для композиции доступен `scores(view, previous)`. Опциональный режим `load(mode=...)` воспроизводит зарегистрированную абляцию. Веса нового решателя лежат в weights.json, версии используемых предшественников указаны в freeze.json.",
         "",f"В чистой копии выполните `python -B banks.py`, `python -B training_order.py`, `python -B screen.py`, `python -B collect.py --cap {n['maps']}`, `python -B quantify.py`, `python -B fit.py`, `python -B physical.py pick`, `python -B freeze.py`, `python -B physical.py hold-1`, `python -B physical.py hold-2` и `python -B audit.py`. Контроль обычного входа находится в verify_api.py. Для восстановления из первичных данных распакуйте raw.zip рядом с исходниками. В нём находятся использованные полные карты, исходные штатные запасы, все контрфактические поездки, проигравшие и совпавшие варианты, а также реальные действия всех сравниваемых политик.",
         "",f"Хеш заморозки — {sha(HERE/'freeze.json')}. Полный переносимый архив budget-returns.zip и архив данных перед публикацией прочитаны целиком и сверены по составу."]
    (release/"README.md").write_text("\n".join(md)+"\n",encoding="utf8")
    with zipfile.ZipFile(release/"raw.zip","w") as z:
        for name in fit["files"]:member(z,"fit/"+name,(HERE/"fit"/name).read_bytes())
        for stage in ("pick","hold-1","hold-2"):
            for f in sorted((HERE/stage).glob("*.json")):member(z,stage+"/"+f.name,f.read_bytes())
        for pattern in ("pilot*.json","early-surface*.json"):
            for f in sorted(HERE.glob(pattern)):member(z,f.name,f.read_bytes())
        keep={Path(f).stem for f in fit["files"]}
        for stage in ("fit","pick"):
            data=[r for r in rows(stage) if stage!="fit" or r["name"] in keep]
            member(z,stage+"-maps.jsonl","".join(json.dumps(r,separators=(",",":"))+"\n" for r in data))
    with zipfile.ZipFile(release/"raw.zip") as z:assert z.testzip() is None
    complete=release/"budget-returns.zip"
    members=[p for p in sorted(release.iterdir()) if p.is_file() and p.name not in (complete.name,"registration.json")]
    with zipfile.ZipFile(complete,"w") as z:
        for p in members:member(z,p.name,p.read_bytes())
    with zipfile.ZipFile(complete) as z:
        assert z.testzip() is None
        for p in members:assert z.read(p.name)==p.read_bytes()
    files={p.name:sha(p) for p in sorted(release.iterdir()) if p.is_file() and p.name!="registration.json"}
    write(release/"registration.json",dict(files=files,freeze=sha(HERE/"freeze.json"),mode=winner))
    print("Release",len(files)+1,files["raw.zip"],files[complete.name],flush=True)
if __name__=="__main__":main()
