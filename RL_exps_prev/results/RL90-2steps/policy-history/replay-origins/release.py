from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from importlib.metadata import version
import platform,re,shutil,sys
from common import HERE,FRESH,EXTERNAL,PAIRS,SHARED,sha,read,write

STAGES=("pick","hold-1","hold-2")
FILES=("common.py","draw_api.py","history.py","evidence.py","controller.py","prefixes.cpp","prefixes.dll","world_draw.dll","build.cmd",
       "pilot.py","examples.py","boundaries.py","collect.py","external_causal.py","service_panel.py","banks.py","verify_draw.py","verify_history.py","verify_positive.py",
       "fit.py","lock.py","physical.py","ledger.py","audit.py","diagnostic.py","panel_scores.py","comparison.py","verify_api.py","unpack.py","release.py",
       "plan.md","decision-plan.md","service-panel.md","excluded.txt","banks.json","pick.jsonl","hold-1.jsonl","hold-2.jsonl",
       "pilot-summary.json","pilot-domain.json","opposite-worlds.json","boundary-controls.json","external-summary.json","fit-fields.json","cal-fields.json",
       "fit-terminal.json","cal-terminal.json","return-head.json","causal-calibration.json","service-panel.json","service-panel-scores.json",
       "pick-lock.json","freeze.json","pick-summary.json","hold-1-summary.json","hold-2-summary.json","physical-cases.json","api-audit.json","api-hold-1.json","api-hold-2.json",
       "audit.json","comparison.json","draw-audit.json","history-audit.json","positive-audit.json","external-effects.json","paired-predictions.json","prediction-summary.json","environment.json")

def zipfiles(path,files):
    with ZipFile(path,"w") as z:
        for k,p in sorted(files):
            info=ZipInfo(k,(1980,1,1,0,0,0));z.writestr(info,p.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
    with ZipFile(path) as z:assert z.testzip() is None

def report():
    fr=read(HERE/"freeze.json");primary=fr["primary"];gate=primary.split("/")[1]
    comp=read(HERE/"comparison.json");phys=comp["physical"][primary+"|wave9"];tot=phys["combined"]
    sums={s:read(HERE/(s+"-summary.json")) for s in STAGES};success=lambda s,m:sums[s]["modes"][m]["outcomes"].get("SUCCESS",0)
    qualifies=tot["net"]>=4 and min(phys[s]["net"] for s in STAGES[1:])>=0
    methods=list(dict.fromkeys(["wave9",primary,*fr["matched"],*fr["specific"],*fr["diagnostic"]]))
    pilot=read(HERE/"pilot-summary.json");p=pilot["counts"];pred=read(HERE/"prediction-summary.json");checks=read(HERE/"history-audit.json")["counts"]
    bound=read(HERE/"boundary-controls.json")["counts"];ex=read(HERE/"opposite-worlds.json")["cases"];external=read(HERE/"external-summary.json")["counts"]
    audit=read(HERE/"audit.json");api=read(HERE/"api-audit.json")["counts"];panel=read(HERE/"service-panel.json")
    earned=read(HERE/"external-effects.json")["counts"];train=read(HERE/"fit-terminal.json")["counts"];calibration=read(HERE/"cal-terminal.json")["counts"];head=read(HERE/"return-head.json")
    positives=read(HERE/"positive-audit.json")["counts"];panel_method=comp["panel"][primary]
    lines=["# Можно ли восстановить прежние решения W9 по текущей памяти?","",
        f"На свежих банках 893347101 и 893347102 замороженная политика `{primary}` завершила **{success('hold-1',primary)}/100 и {success('hold-2',primary)}/100** поездок. W9 завершила {success('hold-1','wave9')}/100 и {success('hold-2','wave9')}/100. В парном сравнении модель добавила {len(tot['gains'])} финишей и потеряла {len(tot['losses'])}, чистое изменение {tot['net']:+d}/200. Заранее установленный квалификационный порог {'выполнен' if qualifies else 'не выполнен'}.",
        "","## Сколько карт выдерживают проверку истории","","Короткий пилот охватил 96 разных учебных геометрий. После одного–шести настоящих шагов W9 истинное начало, время и последовательность движений восстановлены во всех "+f"{p['true_w9']}/{p['true_active']} подходящих случаях. Среди {p['drawn']} различных внутри каждого запроса карт {p['generator']} допускают происхождение из штатного генератора, {p['scan']} допускают некоторый путь с той же полной памятью, {p['policy']} порождают именно такую память после действий W9. Проверка поведения дала дополнительное отсеивание в {p['policy_changes_given_scan']} состояниях. Медиана времени полного пилотного измерения {pilot['elapsed_quantiles'][1]:.3f} с. [Первичный пилот](pilot-summary.json).",
        "","| Выборка | Подходящие снимки | Истинный префикс сохранён | Целых карт | После генератора | После произвольного пути | После W9 | Действительный префикс на восстановленных картах |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,title in (("fit","Обучение"),("cal","Отдельная калибровка")):
        z=pred[k];a=z["counts"];m=z["maps"]
        lines.append(f"| {title} | {a['states']} | {a['true_in_policy']} | {m['worlds']} | {m['generator']} | {m['scan']} | {m['policy']} | {m['correct_full_original']} |")
    domain=read(HERE/"pilot-domain.json")["bounded"]
    lines.extend(["",f"Если учитывать только {domain['states']} пилотных снимков до сервиса, были предложены {domain['worlds']} карт. Для {domain['actual_full']} карт воспроизвелась та же полная история из действительного учебного старта. [Уточнённый знаменатель пилота](pilot-domain.json)."])
    lines.extend(["",f"Отдельный вход W9 был запущен в новой физической среде из каждой принятой гипотезы начала. Число независимо повторённых историй — {sum(v['histories'] for v in positives.values())}. Все {sum(v['decisions'] for v in positives.values())} решений совпали с записями. Сверены конечный снимок и предыдущая пара датчиков. [Сверка всех положительных свидетелей](positive-audit.json)."])
    lines+=["","Последний столбец требует совпадения фактических A, t и всех действий учебного робота. Часть оставшихся карт объясняется другой исходной позицией, временем или последовательностью. Исходная карта использовалась только при измерении. [По геометриям и парным прогнозам](prediction-summary.json).",
        "","## Перенос на реальные финиши","","Во всех заездах робот начинает из A c исходными F/H, исправность расходуется через два шага. В каждой новой сотне по 25 карт H1–H4. Сотня 103 служит для выбора варианта. Две следующие сотни открывались после фиксации SHA.",
        "","| Метод | Подбор 103 | Банк 101 | Банк 102 |","|---|---:|---:|---:|"]
    for m in methods:lines.append(f"| `{m}` | {success('pick',m)} | {success('hold-1',m)} | {success('hold-2',m)} |")
    cases=read(HERE/"physical-cases.json")["stages"]
    for stage in STAGES[1:]:
        for case in cases[stage]:
            ev=case["event"];first=case["services"]
            locations=[f"{x[1]} на ходу {x[0]}" if x else "не достигнут" for x in first]
            lines.extend(["",f"На {case['name']} первое расхождение произошло на ходу {ev['step']} при топливе {ev['stock'][0]} и исправности {ev['stock'][1]}. Ближайшие F/R находились в {ev['gauge']} шагах. После движения W9 они находились в {case['baseline_next']}, после выбора модели — в {ev['observed_next']}. Первый сервис W9 — {locations[0]}, у модели — {locations[1]}. Число ходов {case['steps'][0]} и {case['steps'][1]}, исходы {case['w9']} и {case['candidate']}."])
    lines+=["",f"Число изменённых траекторий основной политики — {tot['counts']['changed']}. Изменение числа поездок, достигших хотя бы первой станции, составило {tot['counts']['first_delta']:+d}, обеих разновидностей сервиса — {tot['counts']['both_delta']:+d}. Двусторонний точный парный p = {tot['sign_p']:.3g}. Дополнительный рубеж составлял +4 финиша на 200 при отсутствии проигравшей сотни. [Парные результаты](comparison.json) · [Отдельные расхождения и повторная проверка после вмешательства](physical-cases.json) · [Заморозка](freeze.json).",
        "","## Ограничения восстановления","",
        f"После заведомого изменения одного раннего движения настоящий старт и время сохранялись у произвольного допустимого пути в {bound['forced/6/arbitrary_original']} случаях. Точная последовательность W9 из настоящего старта совпала в {bound['forced/6/literal_original']}, хотя {bound['forced/6/some_W9_history']} снимкам подошло другое прошлое W9. На подлинных префиксах длины 7–12 горизонта шести шагов хватило для какого-либо объяснения W9 в {bound['beyond/6/some_W9_history']} случаях. Диагностическое расширение до 12 восстановило {bound['beyond/12/literal_original']}/{bound['beyond/12/applicable']} подходящих настоящих историй. Низкая поддержка при автономной езде может возникать вследствие прежнего собственного решения или вычислительной границы. [Опыт с прерванной историей](boundary-controls.json).",
        "",f"На публичных парах скрытых карт совпали все наблюдения и решения W9 на префиксах длины {', '.join(str(c['length']) for c in ex)}. Число начальных пар запасов, совместимых с конечным снимком и всей последовательностью W9, составило {', '.join(str(len(c['exact_W9_stocks'])) for c in ex)}. В первых двух примерах не существует общего действия, позволяющего закончить обе карты. [Полные наблюдения и возможные запасы](opposite-worlds.json).",
        "","## Физические причинные сравнения","",
        f"Отдельно воспроизведены {audit['training']['fit_branches']} учебных и {audit['training']['cal_branches']} калибровочных терминальных ветвей. На каждой W9 доводила реальный эпизод до B или отказа после одного принудительного действия. Разные учебные альтернативы дали +{train.get('rescues',0)}/−{train.get('losses',0)} финишей, на отдельной калибровке — +{calibration.get('rescues',0)}/−{calibration.get('losses',0)}. Для общей регрессии использовано {head['weighted_rows']} сравнений действие–фильтр, коэффициент ridge по пяти группам геометрий составил {head['regularization']}. Отдельная условная выборка риска первого сервиса охватила {len(panel['records'])} H3/H4. В ней было {panel['outcomes']['rescues']} спасённых и {panel['outcomes']['losses']} потерянных альтернатив относительно W9. Парный итог основного правила в этой диагностике составил +{panel_method['gains']}/−{panel_method['losses']}. Эти метки не входили в обучение. [Причинная калибровка](causal-calibration.json) · [Выборка первого сервиса](service-panel.json) · [Выбор среди действий](service-panel-scores.json).",
        "",f"Из переданных 912 учебных расхождений 632 геометрий применимая короткая история имелась у {external['applicable']} снимков, среди них {external['applicable_decisive']} действительно меняли терминальный исход. У {external['policy_supported']} снимков существовала предложенная карта с историей W9. Это отдельный учебный анализ заранее заданной пары действий. Выбирался один ход, затем до конца вела W9. Перевес свыше 0,10 по общему показателю времени и достижимости дал +{earned['raw']['rescue']}/−{earned['raw']['loss']} финишей для всех миров, +{earned['origin']['rescue']}/−{earned['origin']['loss']} после фильтра генератора, +{earned['scan']['rescue']}/−{earned['scan']['loss']} после фильтра произвольной памяти и +{earned['policy']['rescue']}/−{earned['policy']['loss']} после воспроизведения W9. У автономного контроллера набор альтернатив включает все доступные направления. [Ранжирование настоящих вмешательств](external-effects.json).",
        "","## Интерфейс и воспроизведение","","Вход содержит только обычный Observation и текущую пару прежних F/R. Для каждого запроса проверяется до шести предшествующих шагов, до 64 вариантов старта на карту и до 16 точных карт в четырёх ориентациях. Все карты возвращаются в исходную ориентацию перед запуском W9. На равных наборах проверяются все миры, фильтр происхождения, произвольное сканирование и сканирование W9. Рассматриваются полная достижимость до B и время до выхода с возможными остановками на F/R. [Предварительный план](plan.md) · [Правила выбора](decision-plan.md) · [Веса регрессора](return-head.json).",
        "","\x60\x60\x60python","import importlib","entry = importlib.import_module(\"results.RL90-2steps.policy-history.replay-origins.controller\")","model = entry.load()","scores = model.scores(view, previous)","\x60\x60\x60","",
        f"Форма scores(view) хранит только пару штатных измерений и сбрасывает её на старте. Из восьми выходов в порядке N, E, S, W, NE, SE, SW, NW выбирается первый максимум. Штатный интерфейс воспроизвёл {api['native_actions']} физических действий на {api['finished_episodes']} контрольных картах. Независимая буквальная симуляция и отдельное вычисление генераторных границ охватили {checks['maps']} гипотез. Число независимо просчитанных переходов — {checks['state_transitions']}. [Проверка префиксов](history-audit.json) · [Проверка физики](audit.json) · [Проверка интерфейса](api-audit.json).",
        "","Для запуска нужны Python, NumPy, Torch и существующая установка Diplom с W9, опубликованным расчётом полной цепи и survey/paths.bin. Переменная DIPLOM_ROOT задаёт путь к Diplom. Копии обеих DLL лежат рядом с контроллером. Скрипт unpack.py проверяет CRC и извлекает учебные входы и первичные данные. Порядок полного воспроизведения указан в [инструкции](reproduction.md). [SHA-256 файлов](manifest.json)."]
    return "\n".join(lines)+"\n"

def main():
    write(HERE/"environment.json",dict(python=sys.version,numpy=version("numpy"),torch=version("torch"),platform=platform.platform(),
          native="Windows x64, MSVC 14.29 /O2 /EHsc /std:c++17",shared=read(HERE/"draw-audit.json")["binary"],threads=1))
    dest=HERE/"release";dest.mkdir(exist_ok=True)
    files=[*FILES,"reproduction.md",*(p.relative_to(HERE).as_posix() for p in (HERE/"shared-native").glob("*") if p.is_file())]
    for name in files:
        target=dest/name;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(HERE/name,target)
    (dest/"README.md").write_text(report(),encoding="utf8")
    folders=("pilot","fit-fields","fit-terminal","cal-fields","cal-terminal","external","service-panel","trips-pick","trips-hold-1","trips-hold-2")
    raw=[(p.relative_to(HERE).as_posix(),p) for f in folders for p in (HERE/f).glob("*.json")]
    inputs=[("inputs/fresh/"+p.name,p) for p in FRESH.glob("train-*.jsonl")]+[("inputs/"+p.name,p) for p in (EXTERNAL,PAIRS)]
    zipfiles(dest/"raw.zip",raw);zipfiles(dest/"inputs.zip",inputs)
    hashes={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob("*")) if p.is_file() and p.name not in ("manifest.json","complete.zip")}
    write(dest/"manifest.json",dict(files=hashes,raw_files=len(raw),inputs=len(inputs),freeze=sha(dest/"freeze.json")))
    for name in re.findall(r"\[[^\]]+\]\(([^)]+)\)",(dest/"README.md").read_text(encoding="utf8")):assert (dest/name).is_file()
    zipfiles(dest/"complete.zip",[(p,dest/p) for p in (*hashes,"manifest.json")])
    print("release",len(hashes)+2,len(raw),sha(dest/"raw.zip"),sha(dest/"complete.zip"),flush=True)
if __name__=="__main__":main()
