"""Collect independent physical results, raw source pairs, action traces, ancestry and a readable report."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,platform,sys
from rev_banks import HERE,DATA,DEST,DIP,RUN,FRESH,FIT,VALID,GEN,put,sha
ARMS=('W9','primary','joint','fuel-only','any-F','low-stock')
LABEL={'W9':'W9','primary':'Основной','joint':'Всегда после роста F и R','fuel-only':'Всегда при росте только F','any-F':'Всегда при росте F','low-stock':'Совместный рост, малый запас'}
def obj(n):return json.loads((HERE/n).read_bytes())
def zipfiles(n,entries):
    f=HERE/n
    if not f.exists():
        tmp=f.with_suffix('.building')
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
            for p,name in entries:z.write(p,name)
        tmp.rename(f)
    with ZipFile(f) as z:assert z.testzip() is None
def rid(f):return [f['shard'],f['tier'],f['geometry'][:14],f['step'],f['fuel_margin'],f['repair_margin'],f['previous_readings'],f['readings'],f['baseline'][0],f['after_return'][0]]
def report():
    fit=obj('fit.json');freeze=obj('freeze.json');rs=[obj(z+'-sources.json') for z in ('fit','val')]
    strata=[obj(z+'-reserve-strata.json') for z in ('fit','val')];both=obj('both-physical.json');blocks=[obj(s+'-physical.json') for s in ('hold-1','hold-2')]
    main=both['pairs']['W9 -> primary'];g,l=len(main['gain']),len(main['loss']);rep=obj('official-held.json')['summary'];guard=obj('guard-physics.json')['counts'];struct=obj('structural-training.json')['counts']
    wins=lambda d,a:d['arms'][a]['outcomes'].get('SUCCESS',0)
    passed=g-l>=4 and all(wins(q,'primary')>=wins(q,'W9') for q in blocks)
    lines=['# Когда разворот по показаниям датчиков приводит к финишу','',
           f'Основная замороженная политика достигла B {wins(blocks[0],"primary")} раз в первой сотне и {wins(blocks[1],"primary")} раз во второй. W9 решила {wins(blocks[0],"W9")}/100 и {wins(blocks[1],"W9")}/100. Парный результат основного варианта относительно W9 составил +{g}/−{l}. Критерий передачи +4 без проигранной сотни {"выполнен" if passed else "не выполнен"}.','',
           '| Политика | Сотня 1 | Сотня 2 | Выиграно у W9 | Утрачено финишей W9 | Развороты | Повтор через два хода |','|---|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        pair=both['pairs'].get('W9 -> '+a,{'gain':[],'loss':[]});v=both['arms'][a]
        lines.append(f'| {LABEL[a]} | {wins(blocks[0],a)} | {wins(blocks[1],a)} | {len(pair["gain"])} | {len(pair["loss"])} | {v["edits"]} | {v["repeated_two_step_bounces"]} |')
    joint=both['arms']['joint']
    lines+=['',f'У обязательного совместного правила {100*joint["repeated_two_step_bounces"]/max(1,joint["edits"]):.1f}% разворотов повторяли тот же возврат из той же клетки через два хода. Из 200 поездок этого режима по лимиту завершились {joint["outcomes"].get("LIMIT",0)}, без топлива — {joint["outcomes"].get("EMPTY",0)}, с исчерпанной исправностью — {joint["outcomes"].get("BROKEN",0)}.']
    losses=[r for r in obj('held-counterexamples.json') if r['arm']=='primary' and r['ordinary']['outcome']=='SUCCESS']
    if losses:
        r=losses[0];m=r['first_divergence']
        lines+=['',f'На карте {r["geometry"][:14]} ({r["tier"]}, вторая сотня) первый изменённый выбор произошёл после {m[0]} ходов в клетке ({m[1]}, {m[2]}). При топливе {m[6]} и исправности {m[7]} возврат снизил F/R с {m[8]}/{m[9]} до {m[10]}/{m[11]}. За всю поездку основной вариант совершил {r["reversals"]} разворотов и исчерпал исправность на шаге {r["modified"]["steps"]}. W9 достигла B на шаге {r["ordinary"]["steps"]}.']
    lines+=['','| Политика | H1 / 50 | H2 / 50 | H3 / 50 | H4 / 50 |','|---|---:|---:|---:|---:|']
    for a in ARMS:
        lines.append('| '+' | '.join([LABEL[a],*[str(wins(both['tier'][t],a)) for t in ('H1','H2','H3','H4')]])+' |')
    lines+=['','## Почему обязательный возврат закрывает маршрут','',
        'После заморозки мы проверили достижимость B на учебных картах без ограничения запасов. Если обязательное правило сработало в клетке, отличной от B, следующий ход возвращает робота точно туда, откуда он пришёл. Из любой успешной последовательности можно удалить каждый такой двухшаговый выход и возврат. Оставшийся геометрический путь содержит только разрешённые направления. В B можно входить по любому ребру, поскольку поездка завершается до следующего решения.',
        '','| Обязательный разворот | Карты с геометрическим путём до B, fit / 3200 | Валидация / 800 |','|---|---:|---:|']
    for k in ('joint','fuel-only','any-F'):
        lines.append(f'| {LABEL[k]} | {struct["fit"]["all"][k+"_optimistically_reachable"]} | {struct["val"]["all"][k+"_optimistically_reachable"]} |')
    endpoint=sum(struct[s]['all']['any-F_impossible_from_endpoint_readings_alone'] for s in ('fit','val'))
    lines+=['',f'При запрете любого роста F на пути после удаления возвратов дальность F не возрастает до последнего ребра. На {endpoint} из 4000 карт уже значения в A и B исключают финиш, поскольку F(B) > F(A) + 1. На остальных картах проверка направлений с учётом стен также не обнаружила допустимого пути.']
    lines+=['','Поиск разрешал любой выбор во всех состояниях, где правило оставляло свободу. Эти количества задают верхнюю границу числа финишей при конечных запасах. Второй поиск сохранил в состоянии обе клетки, предыдущую и текущую, а также разрешил безрезультатные попытки движения. На 400 проверенных учебных картах оба результата совпали для всех трёх правил. Для всех девяти геометрий, где совместное правило вообще допускало путь, сохранена и проверена конкретная последовательность клеток в joint-geometry-certificates.json. Анализ выполнен только на fit и внутренней валидации.']
    lines+=['','## Парное вмешательство','',
        'Робот хранит два последних фактических показания F и R. Если последний ход исполнен и значение F выросло на единицу, отрицание вектора last_move возвращает на предыдущую клетку. Там оба статических датчика принимают прежние значения. При совместном росте каждый уменьшается на единицу. При росте только F значение R после обратного хода может остаться прежним или увеличиться. На обратный ход расходуются топливо и, согласно обычному двухходовому износу, исправность.',
        '','На каждой исходной поездке W9 записывались все подходящие события, включая совпадение W9 с разворотом. Для сравнения брали максимум три разные клетки. Сначала выбирались первое расхождение при совместном росте и первое при росте только F на другой клетке. Оставшиеся места отдавались совместному росту с наименьшим наблюдаемым запасом; при равенстве выбиралась более ранняя развилка. После одного изменения обычная W9 самостоятельно ехала до B, гибели или лимита. В автономных поездках правило применялось повторно при каждом подходящем наблюдении.','',
        '| Раздел | Событие | Рост на естественном пути | W9 сама повернула назад | Парные развилки | Спасённые карты | Потерянные карты |','|---|---|---:|---:|---:|---:|---:|']
    for r in rs:
        v=r['results']['all'];nat=v['natural']
        for kind,lab in [('joint','F и R'),('fuel-only','только F')]:
            d=r['different_outcomes'][kind];lines.append(f'| {r["split"]} ({r["maps"]}) | {lab} | {nat.get(kind+"_all",0)} | {nat.get(kind+"_already_back",0)} | {v[kind]["pairs"]} | {d["rescue_maps"]} | {d["lost_maps"]} |')
    ev=fit['actual'];elig=fit['qualified']
    lines+=['',f'До измерений для запуска обучения требовались 12 различных учебных карт, где совместный разворот действительно спас B, как минимум три генераторные серии и два уровня. Получено {ev["rescued_maps"]} различных спасённых карт, число серий {ev["shards"]}, число уровней {ev["tiers"]}.']
    if elig:
        lines+=['',f'Трёхклассовая модель предсказывает потерю, сохранение и приобретение B по текущему наблюдению и предыдущим показаниям. На отдельной сотне из четырёх заданных порогов выбран {freeze["primary"]}. Повторное обучение подтвердило веса двух инициализаций.']
    else:
        lines+=['','Подтверждённые спасения не прошли все зарегистрированные условия запуска обучения. Основным остался заранее заданный вариант с малым запасом. Он разворачивается при совместном росте, когда min(топливо − F, 2 × исправность − 1 − R) ≤ 3 и видимое по смещению расстояние Чебышёва до B превышает меньший из доступных ресурсов в ходах. Сотня подбора использовалась для измерения фиксированных абляций.']
    lines+=['','## Наблюдаемый запас на учебных развилках','',
            '| Источник | Событие | Минимальный запас | Пар | Выиграно B | Потеряно B |','|---|---|---|---:|---:|---:|']
    for label,z in zip(['fit','val'],strata):
        for kind,lab in [('joint','F и R'),('fuel-only','только F')]:
            for bucket in ['<=0','1..3','4..8','9..20','>20']:
                a=z['strata'].get(kind,{}).get('minimum_stock',{}).get(bucket,{})
                lines.append(f'| {label} | {lab} | {bucket} | {a.get("total",0)} | {a.get("gain",0)} | {a.get("loss",0)} |')
    lines+=['','Показатели разделены по исходному запасу, до экспериментального хода. Результаты на одной карте могут относиться к нескольким разным развилкам. Поимённые случаи, настоящие остатки и оба терминала сохранены в fit-reserve-strata.json и val-reserve-strata.json. Неизмеренные развилки за пределами трёх выбранных клеток остаются открытым вопросом.','',
        '| Учебная геометрия | Рост | Ход | F/R до возврата | F/R после | Запасы сверх дальности F/R | Исход W9 | Исход с возвратом |','|---|---|---:|---|---|---|---|---|']
    for kind,lab in [('joint','оба'),('fuel-only','только F')]:
        for effect in ['gain','loss']:
            examples=strata[0]['counterexamples'].get(kind+'/'+effect,[])
            if not examples:continue
            a=examples[0];fmt=lambda pair:'/'.join(map(str,pair));lines.append(f'| {a["geometry"][:14]} | {lab} | {a["step"]} | {fmt(a["readings"])} | {fmt(a["previous_readings"])} | {a["fuel_margin"]}/{a["repair_margin"]} | {a["baseline"][0]} | {a["after_return"][0]} |')
    lines+=['',
        '## Независимый повтор','',
        f'Фиксированные режимы прошли {rep["episodes"]} полных автономных поездок на двух новых сотнях, всего {rep["moves"]} ходов. Отдельные экземпляры установленного контроллера повторили все последовательности. На каждом из {rep["reversals"]} фактических вмешательств проверены исполнение предыдущего хода, физическое возвращение в предыдущую клетку, старые показания обоих датчиков и отличие от предложения W9 в этом наблюдении. На ранее выбранных учебных развилках выполнено ещё {guard["blocked_rejected"]} реальных заблокированных попыток. Во всех случаях робот остался на месте и обработчик отклонил событие по двум настоящим показаниям.',
        '',f'В генерации исключено {obj("bank-registration.json")["excluded"]} различных известных геометрий. Потоки 893349101, 893349102 и 893349103 воспроизведены построчно. Во всех сотнях по 25 карт H1–H4. Обе полные истории действий сохранены для каждого парного учебного эксперимента: первая восстанавливается как суффикс естественной поездки, вторая записана явно. Таблица ограничена этими генераторными сериями.','']
    (HERE/'report.md').write_text('\n'.join(lines),encoding='utf-8')
def main():
    report();files=sorted((HERE/'branches').glob('*.json'));assert len(files)==4000
    zipfiles('all-physical-training-pairs.zip',[(f,f.name) for f in files])
    bankfiles=[(FRESH/f'train-{j:03}.jsonl','source/'+f'train-{j:03}.jsonl') for j in FIT]+[(FRESH/f'valid-{j:03}.jsonl','source/'+f'valid-{j:03}.jsonl') for j in VALID]
    zipfiles('geometry-banks.zip',bankfiles+[(HERE/(s+'-maps.jsonl'),s+'-maps.jsonl') for s in ('pick','hold-1','hold-2')])
    for s in ('pick','hold-1','hold-2'):
        zipfiles(s+'-complete-trips.zip',[(f,f.name) for f in sorted((HERE/s).glob('*.json'))])
    zipfiles('implementation.zip',[(f,f.name) for f in sorted(HERE.glob('*.py'))])
    deps=[Path(GEN.__file__),RUN/'curriculum/hard-terminal/hard_banks.py',RUN/'curriculum/hard-terminal/hard_data.py',RUN/'contact/contact-values/contact_audit.py',RUN/'contact/contact-values/contact_data.py',RUN/'service-sequence/second-contact/seq_features.py',*(DIP/'maze').glob('*.py')]
    import numpy,torch
    put(HERE/'reproduce.json',dict(environment=dict(python=sys.version,numpy=numpy.__version__,torch=str(torch.__version__),platform=platform.platform()),training_runtime_files={str(p):sha(p) for p in deps},
        acquisition='From canonical Lab root use Diplom venv python -X utf8 -B. rev_banks.py, rev_data.py fit/val LANE 4. The 2000 fit and 800 validation pre-recorded W9 full paths are available in the curriculum archive; for the remaining 1200 W9 is rerun. The present all-physical-training-pairs.zip includes every path needed to verify or refit.',
        analysis=['rev_verify.py seeds','rev_verify.py physics fit/val','rev_verify.py training fit/val','rev_fit.py','rev_results.py fit/val','rev_threshold_check.py','rev_trials.py pick LANE 4','rev_trials.py freeze','publish_rev.py freeze','rev_trials.py hold-1/hold-2 LANE 2','rev_verify.py hold-1/hold-2 LANE 2','rev_results.py held'],frozen_runtime='rev_policy.load(weights_bytes).choose(stock_observation), fresh controller at episode start.'))
    names={p.name for p in HERE.glob('*.py')}|{p.name for p in HERE.glob('*.zip')}|{p.name for p in HERE.glob('*.json') if p.name not in ('artifact-index.json','submission.json')}|{'report.md','excluded.txt.gz'}
    put(HERE/'artifact-index.json',dict(files={n:dict(bytes=(HERE/n).stat().st_size,sha256=sha(HERE/n)) for n in sorted(names)},installation=str(DEST)))
if __name__=='__main__':main()
