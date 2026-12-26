"""Seal code, weights, raw futures, failed alternatives, and the complete geometry manifests."""
from collections import Counter
import json
from pathlib import Path
import shutil
import zipfile
from banks import HERE,RUN,sha,write,rows

FILES=("controller.py","sources.py","features.py","origin.py","banks.py","collect.py","fit.py","physical.py",
       "freeze.py","audit.py","verify_sources.py","release.py","cross_validation.py","cross-validation.json","preregister.md","pick-plan.md","feature-schema.json",
       "weights.json","model.json","model.json.training.json","banks.json","freeze.json","audit.json","api-audit.json",
       "hold-1.jsonl","hold-2.jsonl")

def main():
    from cross_validation import main as cross_validate
    cross_validate()
    release=HERE/"release";release.mkdir(exist_ok=True)
    for f in FILES:shutil.copy2(HERE/f,release/f)
    read=lambda f:json.loads((HERE/f).read_bytes())
    seal=read("freeze.json");audit=read("audit.json");training=read("model.json.training.json")
    apis=read("api-audit.json")
    modes=["nine","six","safe",seal["simple"],seal["learned"],"only-six:"+seal["winner"],"only-safe:"+seal["winner"]]
    modes=list(dict.fromkeys(modes));tc=audit["terminal"]
    cases=[]
    for stage in ("hold-1","hold-2"):
        for rule in dict.fromkeys((seal["simple"],seal["learned"])):
            z=tc[stage]["results"][rule]
            for effect in ("wins","losses"):
                for name in z[effect]:
                    item=read(stage+"/"+name+".json")
                    modes_here=["nine","six","safe",rule]
                    arms={m:{k:item["out"][m][k] for k in ("outcome","first","steps","overrides","end")}
                          for m in modes_here}
                    changes=[e for e in item["examples"] if rule in e["plans"] and e["plans"][rule]!=e["votes"][0]]
                    cases.append(dict(stage=stage,name=name,geometry=item["geometry"],rule=rule,effect=effect,
                                      arms=arms,decisions=changes))
    write(release/"case-studies.json",cases)
    def successes(stage,k):
        return tc[stage]["results"][k]["outcomes"].get("SUCCESS",0)
    def cell(stage,k):
        z=tc[stage]["results"][k]
        return f"{z['outcomes'].get('SUCCESS',0)} (+{len(z['wins'])}/−{len(z['losses'])})"
    simple,learned,best=seal["simple"],seal["learned"],seal["winner"]
    source=audit["training_source"];base=audit["training_conditional"]
    training_names=training["files"];geos=read("banks.json");counts=audit["ledger"]
    md=["# Выбор хода между wave9 first, wave6 opening и safe-medium","",
        f"После физического подбора зафиксирован {best}. На двух последующих учебных сотнях его результат составил {cell('hold-1',best)} и {cell('hold-2',best)} финишей, в скобках указаны новые и потерянные финиши относительно wave9. Сама wave9 завершила {successes('hold-1','nine')} и {successes('hold-2','nine')} поездок.","",
        "| Политика | Подбор, 100 | Первая сотня | Вторая сотня |","|---|---:|---:|---:|"]
    for k in modes:
        md.append(f"| {k} | {cell('pick',k) if k in tc['pick']['results'] else '—'} | {cell('hold-1',k)} | {cell('hold-2',k)} |")
    if best=="majority":
        md+=["","Правило majority оставляет ход wave9, кроме случаев, когда wave6 и safe-medium вместе голосуют за одно другое направление. Ограничения only-six и only-safe сохраняют голоса обеих политик. При таком правиле любое разрешённое изменение уже поддержано обоими источниками, поэтому обе абляции дают те же действия по построению. Результаты самостоятельных wave6 и safe-medium измерены отдельно."]
    checks=("hold-1","hold-2")
    def sum_field(k,key):
        return sum(tc[s]["results"][k][key] for s in checks)
    win=sum(len(tc[s]["results"][best]["wins"]) for s in checks)
    loss=sum(len(tc[s]["results"][best]["losses"]) for s in checks)
    md+=["",f"Из 200 новых карт арбитр добавил {win} финишей и потерял {loss} ранее успешных. До первой станции он добрался {sum_field(best,'reached_first')} раз, до обоих типов — {sum_field(best,'reached_both')}. У wave9 те же числа составили {sum_field('nine','reached_first')} и {sum_field('nine','reached_both')}."]
    if cases:
        md+=["","В case-studies.json приведены все смены исхода у двух финалистов, включая отдельные полные исходы исходных политик и первый изменённый ход.",""]
        for case in cases:
            arms=case["arms"];rule=case["rule"];moves=case["decisions"]
            if not moves:continue
            e=moves[0];direction=("N","E","S","W","NE","SE","SW","NW")
            names=", ".join(f"{m} {arms[m]['outcome']}" for m in ("nine","six","safe"))
            md.append(f"- {case['name']}. Состояние после {e['step']} реальных ходов, запасы {e['stock']}, дальности {e['dist']}. {rule} выбрала {direction[e['plans'][rule]]} вместо {direction[e['votes'][0]]} и получила {arms[rule]['outcome']}. Полные исходы отдельных источников — {names}.")
    md+=["","В каждой колонке скобки показывают исходы именно тех же геометрий. Абляции only-six и only-safe разрешают взять альтернативный ход только от одного соответствующего источника. Веса и видимые признаки сохраняются. Полный перечень изменений траекторий, исходов и уровней обслуживания находится в audit.json.",
         "",f"Простой финалист — {simple}, обученный финалист — {learned}. Максимум при выборе лучшей целой исходной политики отдельно для каждой известной карты составил {tc['hold-1']['oracle_individuals']} и {tc['hold-2']['oracle_individuals']} финишей. Это описательное сравнение трёх самостоятельных поездок с доступом к их исходам.",
         "","## Настоящие разветвления при обучении","",
         f"На {training['maps']} различных учебных картах поочерёдно управляли все три замороженные политики. На {training['maps_with_disagreement']} картах зафиксированы {training['natural_examples']} разных ранних снимков. Каждое предложенное действие разыграно из копии одной позиции, памяти, фазы и запасов, затем до конца всегда управляла wave9. Всего получено {training['terminal_branches']} терминальных продолжений. Из альтернатив {training['contrasts'].get('1',0)} исправили исход относительно хода wave9 и {training['contrasts'].get('-1',0)} испортили его. Контрасты пришлись на {training['contrast_maps']} геометрий. Остальные исходы сохранены.",
         "",f"Если бы лучший единичный ход был известен после заезда, на {base['examples']} учебных развилках можно было бы наблюдать {base['oracle']} успешных продолжений wave9, по сравнению с {base['nine']}, {base['six']}, {base['safe']} при неизменном выборе соответственно первой, второй и третьей политики. При совместном предложении одного действия оно считается одной ветвью. Распределение источников и контрастов приведено ниже.",
         "","| Источник альтернативы | Выигрыши | Потери | Равный исход |","|---|---:|---:|---:|"]
    for s,z in source.items(): md.append(f"| {s} | {z.get('win',0)} | {z.get('lose',0)} | {z.get('same',0)} |")
    cv=read("cross-validation.json");rule=cv["modes"][best]
    md+=["",f"При дополнительной пятикратной проверке по геометриям семейство выбранного правила на тех же зарегистрированных снимках дало {rule['wins']} условных выигрышей и {rule['losses']} потерь относительно хода wave9. В каждом фолде обе модели обучались заново без оцениваемых карт. Из {cv['contrasts']} контрастных наблюдений лучший из предложенных ходов был выбран {rule['correct_contrast']} раз. Одношаговая проверка использует общее продолжение wave9. Последовательный выбор измерен полными поездками в первой таблице."]
    md+=["","## Что сообщает начальный запас","",
         "В генераторе первая станция получает начальный короткий запас, второй запас превышает его минимум на три единицы. До обслуживания 2h−f отличается от начального значения максимум на единицу. Модель объединяет этот сигнал с запасами, площадью раскрытой памяти, ограничениями на возможное число ходов и допустимыми запасами генератора. Она оценивает тип станционного запроса генератора. Даже верное восстановление этого типа оставляет неопределённым лучший ход для фактического финиша.",
         "","| Банк и траектория wave9 | Снимки | Верная оценка типа | Только знак 2h−f | Обученный порог 2h−f | Только знак h−f |",
         "|---|---:|---:|---:|---:|---:|"]
    for st,t in audit["origin_validation"].items():
        md.append(f"| {st} | {t['observations']} | {t['correct']} | {t['stock_sign']} | {t['stock_threshold']} | {t['shorter_current']} |")
    stat=audit["initial_training_threshold"];ff=stat["types"]["F"];rr=stat["types"]["R"]
    md+=["",f"На всех 1000 предусмотренных для сбора учебных стартов значение 2h₀−f₀ лежит в диапазоне {ff['low']}…{ff['high']} у F и {rr['low']}…{rr['high']} у R. При пороге {stat['cut']:g} получены {len(ff['errors'])} ошибок среди F и {len(rr['errors'])} среди R. Все исключения с исходными ресурсами и отпечатками геометрии приведены в audit.json."]
    first=audit["physical_first_service"]
    different=sum(first[s][best].get("other",0) for s in ("hold-1","hold-2"))
    alternate_wins=sum(first[s][best].get("other_success",0) for s in ("hold-1","hold-2"))
    md+=["",f"На 200 отложенных стартах выбранная политика первой посетила станцию другого типа в {different} поездках. Из них {alternate_wins} завершились финишем. Данные по каждому исходному решателю и по отсутствию обслуживания сохранены в physical_first_service внутри audit.json."]
    md+=["","## Метод и границы","",
         "На каждом расхождении признаки включают 2h−f, запасы и их остаток против двух дальностей, предыдущее изменение обеих дальностей, видимый локальный проход, общую раскрытую область, относительные положения четырёх станций, направления относительно них и разницы трёх оценок. Модели оценивают преимущество по исходу полного финиша при переходе с предложения wave9 на альтернативу, получившую голос. Повторные снимки одной карты делят её суммарный обучающий вес. Поддержаны два предыдущих показания и первый максимум восьми оценок. Геометрический идентификатор, истинный начальный запрос, число реальных прошлых шагов и физическая карта недоступны политике.",
         "",f"Учебные карты для сбора выбраны хешированием large[8100:9100], для физического подбора — large[9500:9600]. Две отложенные сотни с seed 63124387 и 63124619 сгенерированы до исходов, с исключением геометрий всех 14 400 строк старых E-0016 original/sequence/large train. Обе содержат 25 стартов каждого H1–H4, совместных геометрий нет. Не открывались исторические контрольные, dev, inverse-history и центральные банки. Сходство семейства генератора с прежним обучением сохраняется.",
         "",f"Независимым целочисленным регистратором повторены все {counts['fit_completed_branches']} учебных терминальных ветвей, {counts['pick_full_routes']} полных физических оценок подбора и {counts['hold-1_full_routes']+counts['hold-2_full_routes']} оценок двух сотен. Проверены все действия, физическая допустимость, фаза расхода, первые станции, конечные координаты и оба запаса. Дополнительно проверены {apis['counts']['identical_source_logits']} оценок штатных исходных моделей и {apis['counts']['candidate_snapshot_calls']} совпадений явного и пошагового API победителя.",
         "","## Воспроизведение","",
         "В каталоге публикации используйте установленный Python среды Diplom и DIPLOM_ROOT. Код контроллера читает веса рядом с собой. Для обычного вызова подходит `controller.load().scores(view)`, для явной композиции — `controller.load().scores(view, previous)`. Порядок оценки совпадает с tuple(Move). Файл weights.json содержит выбранный режим, все коэффициенты и модели типа запроса.",
         "",f"В отдельной копии запустите `python -B banks.py`, `python -B collect.py 0 {training['maps']}`, `python -B fit.py`, `python -B physical.py pick`, `python -B freeze.py`, `python -B physical.py hold-1`, `python -B physical.py hold-2` и `python -B audit.py`. Для штатных источников предусмотрена `python -B verify_sources.py`. Первые пилотные записи некоторых естественных маршрутов доведены после станции до финиша. Для обучения используются только общие ранние снимки и их терминальные ветви. Архив raw.zip содержит именно использованные неизменные записи, оба промежуточных обучения, каждую поездку и соответствующие карты. Для точной побайтовой сборки из этих записей распакуйте архив до запуска fit.py.",
         "",f"Заморозка имеет SHA-256 {sha(HERE/'freeze.json')}. Исходные веса wave9, wave6 и safe-medium восстанавливаются по трём каноническим записям, их SHA-256 приведены в freeze.json."]
    (release/"README.md").write_text("\n".join(md)+"\n",encoding="utf8")
    with zipfile.ZipFile(release/"raw.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        def add(name,data):
            entry=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            z.writestr(entry,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
        for f in training_names:add("fit/"+f,(HERE/"fit"/f).read_bytes())
        for stage in ("pick","hold-1","hold-2"):
            for f in sorted((HERE/stage).glob("*.json")):add(stage+"/"+f.name,f.read_bytes())
        for f in sorted(HERE.glob("interim*.json")):add(f.name,f.read_bytes())
        take={Path(n).stem for n in training_names}
        for stage in ("fit","pick"):
            data=[r for r in rows(stage) if stage!="fit" or r["name"] in take]
            add(stage+"-maps.jsonl","".join(json.dumps(r,separators=(",",":"))+"\n" for r in data))
    with zipfile.ZipFile(release/"raw.zip") as z:assert z.testzip() is None
    bundle=release/"arrival-arbitration.zip"
    entries=[f for f in sorted(release.iterdir()) if f.is_file() and f.name not in ("registration.json",bundle.name)]
    with zipfile.ZipFile(bundle,"w") as z:
        for f in entries:
            info=zipfile.ZipInfo(f.name,date_time=(1980,1,1,0,0,0))
            z.writestr(info,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        for f in entries:assert z.read(f.name)==f.read_bytes()
    reg={f.name:sha(f) for f in sorted(release.iterdir()) if f.is_file() and f.name!="registration.json"}
    write(release/"registration.json",dict(files=reg,selected=best,freeze=sha(HERE/"freeze.json")))
    print("release",len(reg)+1,reg["raw.zip"],flush=True)

if __name__=="__main__":main()
