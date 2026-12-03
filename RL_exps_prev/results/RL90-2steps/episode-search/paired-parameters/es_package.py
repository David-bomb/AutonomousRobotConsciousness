"""Prepare the recorded comparisons, reproducible runtime, and verifiable local release."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,platform,sys
from es_banks import HERE,DEST,RUN,DIP,GEN,put,sha
from es_analysis import obj
def archive(name,entries):
    f=HERE/name;items=list(entries)
    if not f.exists():
        out=f.with_suffix('.building')
        with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=7) as z:
            for p,n in items:z.write(p,n)
        out.rename(f)
    with ZipFile(f) as z:
        assert z.testzip() is None and set(z.namelist())=={n for _,n in items}
def report():
    train=obj('training-done.json');opt=obj('optimizer-audit.json');f=obj('freeze.json');official=obj('official-repeat.json')['counts'];multiple=obj('multiple-decision-results.json');both=obj('both-physical.json');blocks=[obj(s+'-physical.json') for s in ('hold-1','hold-2')]
    result=both['pairs']['W9 -> primary'];vsrandom=both['pairs']['random -> primary'];vsinit=both['pairs']['initial -> primary'];pick=f['table'];met=both['arms']['primary']
    passed=result['net']>=4 and all(x['pairs']['W9 -> primary']['net']>=0 for x in blocks)
    title='Парный поиск восьми постоянных параметров по факту финиша'
    lines=['# '+title,'',f"Основная политика прошла {blocks[0]['arms']['primary']['success']}/100 и {blocks[1]['arms']['primary']['success']}/100. W9 прошла {blocks[0]['arms']['W9']['success']}/100 и {blocks[1]['arms']['W9']['success']}/100. На 200 картах число новых финишей относительно W9 составило {result['gains']}, число потерянных — {result['losses']}. Условие передачи директору (+4 суммарно при неотрицательной разнице на каждой сотне) {'выполнено' if passed else 'не выполнено'}.",'',
        '## Полные поездки на незнакомых геометриях','',
        '| Политика | Сотня 101 | Сотня 102 | Новых / потерянных к W9 | Правки на двух и более клетках, из 200 | Общие ходы | Фактические посещения F / R |','|---|---:|---:|---:|---:|---:|---:|']
    for n,label in [('W9','W9, нулевая поправка'),('initial','Фиксированный начальный вектор'),('primary','Парный поисковый градиент'),('random','Равнобюджетный случайный поиск')]:
        x=both['arms'][n];lines.append(f"| {label} | {blocks[0]['arms'][n]['success']} | {blocks[1]['arms'][n]['success']} | {x['rescues']} / {x['losses']} | {x['multi_cell']} | {x['steps']} | {x['refuels']} / {x['repairs']} |")
    rg=[z['pairs']['W9 -> random']['net'] for z in blocks]
    lines+=['',f"Число финишей случайного контроля относительно W9 изменилось на {rg[0]:+d} и {rg[1]:+d} соответственно. Основной проверяемый вариант ES был объявлен до этих поездок."]
    lines+=['',f"На тех же 200 геометриях парный счёт основной политики к случайному контролю составил +{vsrandom['gains']}/−{vsrandom['losses']}, а к начальному вектору +{vsinit['gains']}/−{vsinit['losses']}. Двусторонний точный тест Мак-Немара для основной версии против W9 дал p = {result['discordant_exact_p']:.4g}. Оценка относится к двум новым стратифицированным сотням по 25 карт каждого H1–H4, семена 893353101/102.",'',
        '## Измерение масштаба и обучение','',
        '| Радиус | Несогласные пары исходов, из 96 | Различных карт с расхождением, из 24 | Общая доля успеха знаков | Новых / потерянных к W9, из 192 | Эпизоды с правками на нескольких клетках |','|---:|---:|---:|---:|---:|---:|']
    for n,m in opt['scale'].items():lines.append(f"| {n} | {m['discordant']} | {m['distinct_discordant_maps']} | {m['mean_success']:.3f} | {m['rescues']} / {m['losses']} | {m['multiple_cells']} |")
    lines+=['',f"Заранее заданное правило выбрало радиус {train['radius']}. В каждом из {train['rounds']} раундов обе программы из каждой из двух инициализаций оценили текущий вектор и двенадцать его возмущений на тех же 24 новых картах, по шесть карт каждого уровня трудности. Итого по {train['logical_rides_per_algorithm']} полных поездок на программу с учётом двух инициализаций. Совпадающие участки движения рассчитаны один раз. Единственная награда равнялась единице при физическом входе в B, во всех остальных терминалах нулю.",'',
        f"На сотне подбора 893353103 выбраны {f['primary']} ({pick[f['primary']]['success']}/100) и {f['random']} ({pick[f['random']]['success']}/100). До открытия отложенных исходов зафиксированы веса, способ обращения к программе, файлы штатной политики W9 и процедуры проверки. SHA-256 итогового списка исполнения {sha(HERE/'seal.json')}. Вход каждой версии — штатное наблюдение и предыдущие фактические расстояния до F/R. Параметры постоянны в течение всей поездки. Координаты признаков описаны в registration.md и es_policy.py.",'',
        '## Что изменили последующие решения','']
    cases=multiple['pairs']['first-only -> full'];skip=multiple['pairs']['skip-first -> full'];rr=multiple['outcomes']
    lines+=[f"На 192 учебных картах W9 достигла B {rr['W9'].get('SUCCESS',0)} раз, а полная политика {rr['full'].get('SUCCESS',0)} раз. Если применять поправку только при первом расхождении и затем вернуть W9, число финишей равно {rr['first-only'].get('SUCCESS',0)}. Если пропустить первое расхождение и затем следовать политике ES, итог равен {rr['skip-first'].get('SUCCESS',0)}. При общем первом отличающемся действии последующие изменения дали парный счёт +{cases['gains']}/−{cases['losses']}. Сравнение полной политики с пропуском первого изменения дало +{skip['gains']}/−{skip['losses']}. Полная версия несколько раз меняла решение на {multiple['full_repeated_disagreements']} из 192 учебных карт.",'',
        '## Проверка и границы','',f"Все {official['cold_episodes']} отложенных эпизодов выполнены ещё раз через установленный контроллер с начала карты. Совпали {official['cold_native_steps']} последовательных действий и все конечные позиции, остатки ресурсов, посещения и причины завершения. Для нулевой поправки на {official['byte_exact_W9_scores']} штатных наблюдениях совпали форма, числовой тип и байты всех восьми оценок действий W9. Все физические пути основной серии дополнительно перепроверены отдельной клеточной моделью Board.go.",'',
        f"Учебный набор состоит из восьми групп по 24 геометрии, включая пилот. Пары направлений одной группы проверялись на общих картах и статистически зависимы. Обе оценочные сотни геометрически отделены от обучения и подбора. Квитанция допуска включает {obj('banks.json')['excluded']} известных геометрий. Три сотни повторно сгенерированы по семенам, а SHA наследуемых файлов W9 и доступные отпечатки их геометрий проверены в generation-proof.json. Исторические контрольные результаты в этом опыте не измерялись.",'',
        '## Данные','', 'Оптимизационные запросы и полный терминал каждого знака хранятся в training-and-pilot-trips.zip. Для каждой геометрии arms указывает номер пути в paths. Поля actions и w9_actions_on_path содержат по одному байту с индексом движения на каждый физический шаг. Поле terminal хранит исход, x, y, топливо, исправность, число шагов, посещения F и R. В optimizer-audit.json независимо пересчитаны все обновления и бюджеты. В both-physical.json перечислены все спасения и потери. Для каждого указаны геометрия, первый разошедшийся ход и оба терминала. Отдельные архивы включают полные поездки, повтор через опубликованный интерфейс и учебные причинные вмешательства. Команды восстановления и версии зависимостей сохранены в reproduce.json.']
    counts=opt['training']
    lines+=['','## Финиши в ходе поиска','',
            'Каждый ряд относится к отдельным 24 учебным картам. Показаны центральные векторы до обновления. Последний столбец считает несогласные терминалы у пар противоположных знаков двух инициализаций ES, всего 288 пар на строку.','',
            '| Раунд | W9 | ES, поток 1 / 2 | Случайный поиск, поток 1 / 2 | Несогласные пары ES |','|---:|---:|---:|---:|---:|']
    for row in opt['rounds']:
        aa=row['arms'];x=aa['ES0']['center'];base=x['success']-x['rescues']+x['losses']
        discord=sum(aa[k]['plus_only']+aa[k]['minus_only'] for k in ['ES0','ES1'])
        lines.append(f"| {row['round']} | {base} | {aa['ES0']['center']['success']} / {aa['ES1']['center']['success']} | {aa['RS0']['center']['success']} / {aa['RS1']['center']['success']} | {discord} |")
    sizes={alg:[r['arms'][alg+str(i)]['update_rms'] for r in opt['rounds'] for i in range(2)] for alg in ('ES','RS')}
    lines+=['',f"Среднее фактическое изменение координат вектора за обновление, измеренное через RMS, составило {sum(sizes['ES'])/len(sizes['ES']):.3f} у ES и {sum(sizes['RS'])/len(sizes['RS']):.3f} у случайного поиска. Сравнение оценивает целые процедуры обновления при общем бюджете физических поездок."]
    cos=[r['ES_gradient_cosine'] for r in opt['rounds'] if r['ES_gradient_cosine'] is not None]
    if cos:lines+=['',f"Косинус между предложенными обновлениями двух независимых потоков ES на общих картах был положителен в {sum(x>0 for x in cos)} из {len(cos)} раундов. Среднее {sum(cos)/len(cos):.3f}, диапазон от {min(cos):.3f} до {max(cos):.3f}. С первого обновления у потоков были собственные центры поиска."]
    lines+=['','## Физический бюджет обучения','',
            f"Вместе с отдельными заездами W9 число запросов на целую поездку составило {counts['logical_episodes']}, суммарное число логических шагов — {counts['logical_moves']}. Уникальных пар из вектора и геометрии было {counts['unique_parameter_vectors']}. Число различных полных последовательностей действий составило {counts['distinct_full_action_tapes']}. При совместном расчёте общих участков число реальных вызовов Environment.step составило {counts['physical_step_calls']}, число вызовов оценщика W9 при промахе кеша — {counts['unique_score_states']}. Счётчик unique_score_states включает повторное вычисление, если наблюдение и предыдущие показания были вытеснены из кеша. Число шагов, восстановленных в групповых поездках из точного периода с совпадающими запасами, наблюдением и чётностью, равно {counts['cycle_group_steps']}. Независимая физическая перепроверка проходит развёрнутые действия."]
    lines+=['',f"На {counts.get('mixed_terminals_maps',0)} из {24*train['rounds']} геометрий этого этапа хотя бы один из запрошенных маршрутов достиг B и хотя бы один завершился неудачей. Число карт со всеобщим успехом равно {counts.get('all_entered_B_maps',0)}, число карт со всеобщей неудачей — {counts.get('none_entered_B_maps',0)}. Число физических поездок включает общие геометрии направлений и обеих программ."]
    flat=opt['largest_flat_failure']
    if flat:lines+=['',f"Например, на учебной карте {flat['geometry'][:12]} ({flat['tier']}, раунд {flat['round']}) агенты совершили {flat['logical_moves']} ходов по {flat['distinct_tapes']} разным лентам. Ни одна не достигла B. Для этой карты все парные разности терминальной награды равнялись нулю."]
    examples=obj('held-first-differences.json')['cases']
    if examples:
        lines+=['','## Первое расхождение в парных заездах','']
        for sign,word in [(1,'Новый финиш'),(-1,'Потерянный финиш')]:
            case=next((r for r in examples if r['gain']==sign),None)
            if case is None:continue
            name,value=max(case['terms'].items(),key=lambda p:abs(p[1]))
            lines.append(f"{word} на {case['split']}, {case['geometry'][:12]}, {case['tier']}. На ходу {case['step']+1} в клетке {case['position']} при запасах {case['fuel']} топлива и {case['health']} исправности W9 выбрала {case['stock_action']}, основная политика {case['primary_action']}. Отставание нового действия по W9 было {case['stock_score_margin']:.3g}. Самый крупный по модулю вклад внесла координата {name} ({value:+.3g}). W9 завершила эпизод на шаге {case['W9_terminal'][5]} с исходом {case['W9_terminal'][0]}, а ES — на шаге {case['primary_terminal'][5]} с исходом {case['primary_terminal'][0]}.")
            lines.append('')
        lines.append('Полная разбивка восьми вкладов и первые фактические посещения станций для каждой такой карты сохранены в held-first-differences.json. Отдельный вклад описывает вычисление первого выбора. Итогом маршрута управляют также последующие решения.')
    output=('\n'.join(lines)+'\n').encode('utf-8');p=HERE/'report.md'
    if p.exists() and (HERE/'artifact-index.json').exists():assert p.read_bytes()==output
    else:p.write_bytes(output)
    return passed
def main():
    stats=Counter()
    for p in (HERE/'training-repeat').glob('*.json'):
        d=json.loads(p.read_bytes());stats['maps']+=1;stats['cold_episodes']+=len(d['checks']);stats['verified_actions']+=sum(q['terminal'][5] for q in d['checks'].values())
    assert stats['maps']==2*obj('training-done.json')['rounds']
    put(HERE/'training-repeat.json',dict(checks=stats,full_tape_and_terminal_mismatches=0))
    passed=report()
    phases=['pilot']+[f'round-{i}' for i in range(1,obj('training-done.json')['rounds']+1)]
    def entries(splits):
        for split in splits:
            for p in sorted((HERE/split).glob('*.json')):yield p,split+'/'+p.name
    archive('training-and-pilot-trips.zip',entries(phases));archive('pick-trips.zip',entries(['pick']))
    for s in ('hold-1','hold-2'):archive(s+'-trips.zip',entries([s,s+'-repeat']))
    archive('train-intervention-and-repeat.zip',entries(['multiple-decisions','training-repeat']))
    archive('geometry-banks.zip',[(p,p.name) for p in sorted(HERE.glob('*-maps.jsonl'))])
    from rev_banks import FRESH
    import numpy,torch
    sources=[Path(GEN.__file__),RUN/'reverse-gauge/reverse-choice/rev_banks.py',RUN/'reverse-gauge/reverse-choice/rev_data.py',RUN/'curriculum/hard-terminal/hard_banks.py',RUN/'curriculum/hard-terminal/hard_data.py',RUN/'contact/contact-values/contact_audit.py',RUN/'contact/contact-values/contact_data.py',RUN/'service-sequence/second-contact/seq_features.py',*[FRESH/f'train-{i:03}.jsonl' for i in range(110,144)]]
    sources.extend([RUN/'reverse-gauge/reverse-choice/rev_policy.py',RUN/'curriculum/hard-terminal/hard_policy.py',RUN/'contact/contact-values/contact_banks.py',RUN/'wave9/seal.json',*(DIP/'maze').glob('*.py')])
    for role in ['reverse-gauge/reverse-choice','curriculum/hard-terminal','contact/contact-values','service-sequence/second-contact']:
        manifest=RUN/role/'artifact-index.json'
        if manifest.is_file():sources.append(manifest)
    put(HERE/'reproduce.json',dict(python=sys.version,platform=platform.platform(),numpy=numpy.__version__,torch=str(torch.__version__),runtime='es_policy.load(weights_bytes).choose(Observation), fresh controller for each episode',archived_replay='Unpack training-and-pilot-trips.zip, pick-trips.zip, hold-1-trips.zip, hold-2-trips.zip and train-intervention-and-repeat.zip preserving subdirectories alongside the top-level artifacts in an isolated study copy. Use es_banks.py replay for the captured exclusions and es_analysis.py optimizer and selection for a clock-independent reproduction of all updates and weights.',order=['es_banks.py replay','build_public.cmd (optional native routes with equivalent Python fallback)','es_drive.py','es_verify.py banks','es_search.py learn','es_search.py pick','es_verify.py seal','publish_es.py freeze','es_search.py held','es_verify.py repeat','es_verify.py causal','es_verify.py training-repeat','es_analysis.py optimizer / selection / held / secondary / differences','es_package.py','es_submit.py','publish_es.py complete'],working_directory='From canonical Research Lab root using Diplom venv python -X utf8 -B',training_inputs={str(p):sha(p) for p in sources},handoff=passed))
    names={p.name for p in HERE.iterdir() if p.suffix in ('.py','.cpp','.dll','.cmd','.md','.json','.jsonl','.gz','.zip') and p.name not in ('submission.json','artifact-index.json')}
    put(HERE/'artifact-index.json',dict(files={n:dict(bytes=(HERE/n).stat().st_size,sha256=sha(HERE/n)) for n in sorted(names)},installation=str(DEST)))
if __name__=='__main__':main()
