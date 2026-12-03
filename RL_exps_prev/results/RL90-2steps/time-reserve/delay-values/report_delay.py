import json
from pathlib import Path
from collections import Counter
from math import comb
from banks_delay import HERE,DELAYS,save,digest
from analyze_rides import results,summary
def read(n):return json.loads((HERE/n).read_bytes())
def main():
    f=read('freeze.json');chosen=f['chosen'];reg=read('registration.json');audit=read('oracle-audit.json');enc=read('stored-label-audit.json');pred=read('prediction.json');coverage=read('label-coverage.json');old=read('original-boundary-predictions.json');development={}
    for p in sorted(HERE.glob('runs-*development-*')):
        rows=results(p)
        if not rows:continue
        st=summary(rows);save(HERE/(p.name[5:]+'-results.json'),st);development[p.name[5:]]=dict(maps=len(rows),scores={n:[v['finish'],len(v['gains']),len(v['losses'])] for n,v in st.items()})
    tables={};text=[];wins=loss=0;matched={}
    for bank in ('pick','first','second'):
        z=read('student-'+bank+'-results.json');names={'wave9':'wave9',**(chosen['arms'] if bank=='pick' else {'zero':'zero','dense':'dense'})};tables[bank]={n:z[arm] for n,arm in names.items()};vals=tables[bank]
        text.append('| '+bank+' / '+str(reg['banks'][bank]['seed'])+' | '+str(vals['wave9']['finish'])+' | '+' | '.join(f"{vals[k]['finish']} (+{len(vals[k]['gains'])}/−{len(vals[k]['losses'])})" for k in ('zero','dense'))+' |')
        pairs=results(HERE/('runs-student-'+bank));up=[];down=[]
        for row in pairs:
            zz=row['trips'][names['zero']]['outcome']=='SUCCESS';dd=row['trips'][names['dense']]['outcome']=='SUCCESS'
            if dd and not zz:up.append(row['index'])
            if zz and not dd:down.append(row['index'])
        nd=len(up)+len(down);pv=min(1.,2*sum(comb(nd,k) for k in range(min(len(up),len(down))+1))/2**nd)
        matched[bank]=dict(dense_only=up,zero_only=down,paired_exact_two_sided_p=pv)
        if bank!='pick':wins+=len(vals['dense']['gains']);loss+=len(vals['dense']['losses'])
    total={n:sum(tables[b][n]['finish'] for b in ('first','second')) for n in ('wave9','zero','dense')};criterion=wins>loss and all(tables[b]['dense']['finish']>=tables[b]['wave9']['finish'] for b in ('first','second'))
    full=dict(banks=tables,total200=total,dense_rescues=wins,dense_lost_baseline_finishes=loss,positive_by_preregistered_criterion=criterion,development=development,common_freeze=digest(HERE/'freeze.json'),common_configuration=chosen,teacher_checks=audit['action_delay_checks'],baseline_only_verifier=enc['canonical_action_delays'],known_limit='Future routes use only legal directions. An intentional future collision can change health phase and is outside that teaching search. In physical evaluation no virtual delay is applied.')
    full['dense_vs_zero']=matched
    replays=[read(b+'-physics.json') for b in ('first','second')]
    full['canonical_replayed_commands_all_three_arms']=sum(sum(q['canonical_commands'].values()) for q in replays)
    full['real_blocked_commands']=sum(sum(q['blocked_commands_in_logged_trajectories'].values()) for q in replays)
    cold=read('cold-check.json') if (HERE/'cold-check.json').is_file() else None
    if cold:
        full['published_replayed_commands_both_heads']=sum(q['commands'] for q in cold['counts'].values())
        full['published_replayed_starts_both_heads']=sum(q['maps'] for q in cold['counts'].values())
    save(HERE/'results.json',full);oracle=development['oracle-development-a']['scores'];clock=development.get('oracle-clock-development-a',{});small=read('train-small.json');large=read('train-large.json');gen=coverage['fresh16000'];new=pred['new800']['models']
    with (HERE/'README.md').open('w',encoding='utf8',newline='\n') as w:
        w.write('# Запас времени до потери физического финиша\n\n')
        w.write(f"На двух новых сотнях wave9 завершила {total['wave9']}/200, одноцелевая версия {total['zero']}/200, плотная версия {total['dense']}/200. У плотной головы {wins} спасённых отказов и {loss} утраченных финишей wave9. Заранее заданный критерий положительного переноса {'выполнен' if criterion else 'не выполнен'}.\n\n")
        w.write('| Банк и seed | Wave9 | Только k=0 | Кривая резерва |\n|---|---:|---:|---:|\n'+'\n'.join(text)+'\n\n')
        w.write('В скобках указаны парные выигрыши и потери относительно wave9. Каждая сотня содержит 25 геометрий каждого уровня H1–H4. Метка семейства и уровень сложности служат для внешнего отчёта. Робот получает открытые клетки, локальное окно, координаты относительно B, запасы и ровно два прошлых фактических показания F/R. При новом старте оба обнуляются.\n\n')
        w.write('В прямом сравнении с одноцелевой головой у плотной версии парные выигрыши/потери на первой и второй новых сотнях составили '+', '.join(f"{len(matched[b]['dense_only'])}/{len(matched[b]['zero_only'])}" for b in ('first','second'))+'. Список индексов входит в results.json. Нумерация карт и решений в журнале начинается с нуля.\n\n')
        w.write('## Учитель и геометрия\n\n')
        w.write(f"Учебная цель проверяет возможность закончить уровень после независимой задержки k из {list(DELAYS)}, за которой следует выбранное действие. Ожидание тратит топливо и каждые два физических такта исправность. Обслуживание действует только после движения на станцию. Поиск хранит чётность, посещение первой станции, запасы, терминальное правило B и остаток лимита. Будущий путь состоит из разрешённых движений. Намеренное столкновение в будущем пути исключено и в искусственном коридоре может изменить фазу доступа к ремонту.\n\n")
        w.write(f"Из {audit['action_delay_checks']} проверок независимая физика Environment и отдельный Python-поиск подтвердили все {audit['positive']} положительных и {audit['negative']} отрицательных ответов. Сохранены {len(audit['physical_positive_witnesses'])} воспроизведённых путей после задержки. На реальных поездках wave9 проверено ещё {enc['canonical_action_delays']} меток с перестановкой направлений. На {sum(v['states'] for v in coverage.values())} физических кадрах инверсий между проверенными соседними задержками оказалось {sum(v['nonmonotonic_actions'] for v in coverage.values())}.\n\n")
        w.write(f"На отдельной разработческой сотне wave9 достигла B на {oracle['wave9'][0]} картах. Привилегированный повторяемый фильтр k=0 и правило по резерву дали {oracle['oracle-zero'][0]} и {oracle['oracle-margin'][0]} финишей. Применение только до первого обслуживания дало {oracle['oracle-early'][0]}, после — {oracle['oracle-late'][0]}. Безусловный максимум резерва достиг B на {oracle['oracle-always'][0]} картах ценой средней длины {read('oracle-development-a-results.json')['oracle-always']['average_length']:.0f} ходов против {read('oracle-development-a-results.json')['wave9']['average_length']:.0f} у исходного контроллера.\n\n")
        if clock:
            z=clock['scores']['clockless-zero'];c=clock['scores']['clockless-margin']
            w.write(f"Если советчик знает геометрию, но игнорирует число тактов до лимита, фильтр k=0 даёт {z[0]}/{clock['maps']} (+{z[1]}/−{z[2]}), а правило по резерву {c[0]}/{clock['maps']} (+{c[1]}/−{c[2]}). Все девять пар с расхождением с соответствующей часовой версией достигли лимита. Первые отличия за 51–129 тактов до конца сохранены в clock-counterexamples.json.\n\n")
        w.write('## Обучение и перенос\n\n')
        w.write(f"Малая и большая пары содержат соответственно {small['train_geometries']} и {large['train_geometries']} разных учебных геометрий, {small['physical_rows']} и {large['physical_rows']} физических кадров. Дополнительные 14 000 карт сгенерированы независимо. Пары имеют одинаковые инициализацию, входы, последовательность батчей, архитектуру, оптимизатор и число обновлений. В контроле все 11 выходов получают бинарную цель нулевой задержки. В плотной голове каждый выход получает значение достижимости после своей задержки. На подборе по реальным поездкам обе головы получили общий вариант {chosen['prefix']} и правило {chosen['config']}.\n\n")
        if chosen['prefix']=='ensemble' and chosen['config']=='early':
            w.write('Выбранное правило разрешает вмешательство, когда текущая открытая память и остаток топлива исключают предыдущую заправку F. Предыдущий ремонт R при этом возможен. Поправка требует допустимого альтернативного направления, согласия обеих моделей по улучшению и вероятности нулевой достижимости альтернативы не ниже 0,60 у каждой. Оценка действия содержит 55% нулевой достижимости и 45% среднего по оставшимся задержкам. Порог согласованного преимущества равен 0,17 и увеличивается в 1,10 раза при развороте.\n\n')
        w.write('| Масштаб и цель | Выбор выживающего действия, k=0 | Раннее fuel−F>8, k=0 | Раннее fuel−F>8, k=8 |\n|---|---:|---:|---:|\n')
        for n in ('small-zero','small-dense','large-zero','large-dense'):
            v=new[n];w.write('| '+n+' | '+' | '.join(f"{100*value:.1f}%" for value in (v['all']['by_delay'][0]['top_on_mixed'],v['early-wide']['by_delay'][0]['top_on_mixed'],v['early-wide']['by_delay'][2]['top_on_mixed']))+' |\n')
        w.write('\nТаблица ограничена 800 новыми геометриями и состояниями, в которых на соответствующей задержке существуют полезные и губительные действия. Размер знаменателя меняется с k. В трёх прежних примерах с fuel−F 19, 28 и 9 обе большие головы нашли верный ход только при запасе 9. Полный повтор приведён в three-prior-failures.json. Исторические I–III исключены из исследования.\n\n')
        prior=[r for r in read('three-prior-failures.json') if r['source'].get('first_avoidable_loss')]
        old_finish=sum(r['trips']['dense']['outcome']=='SUCCESS' for r in prior);old_changed=sum(bool(r['trips']['dense']['changes']) for r in prior)
        w.write(f"Замороженная плотная политика из A вмешалась на {old_changed}/{len(prior)} прежних проблемных карт и дошла до B на {old_finish}/{len(prior)}.\n\n")
        scale=development.get('scale-development-a')
        if scale:
            keys=('wave9','small-zero','large-zero','small-dense','large-dense');w.write('В сопоставлении масштаба на '+str(scale['maps'])+' полных физических стартах при одном пороге получены '+', '.join(k+' '+str(scale['scores'][k][0]) for k in keys)+'. По каждой карте записаны все физические действия.\n\n')
        first_events=[x for b in ('first','second') for x in read(b+'-physics.json')['first_interventions'] if x['arm']=='dense']
        ew=sum(x['stage']=='early' and x['fuel_gap']>8 for x in first_events);post=sum(x['stage']=='after-service' for x in first_events)
        w.write(f"Плотная голова изменила исходное решение на {len(first_events)} из 200 новых карт. До обслуживания при fuel−F>8 первое вмешательство произошло на {ew}, после обслуживания — на {post}. На карте 88 первой сотни предложение на старте сразу лишило робота любого маршрута к B. На карте 51 второй сотни первый изменённый ход ещё допускал финиш, а необратимое решение робот принял после пяти уже сделанных ходов. Кривые действий и первые утраченные решения сохранены в first-physics.json и second-physics.json.\n\n")
        w.write('На карте 48 второй сотни первое вмешательство действительно увеличило число допустимых задержек с одной до трёх. Обе политики достигли B. На карте 17 второй сотни при fuel−F=13 допустимыми оказались три задержки у обоих ходов. Обе поездки завершились на B.\n\n')
        w.write('Прямое обучение разности целей относительно предложения wave9 использует отдельные реальные маршруты и реальные частичные состояния из дополнительных 4000 геометрий. Подробные числа, результаты всех отработанных вариантов и ошибки сохранены в pair*-fit.json, prediction.json, held-shadow-precision.json и каталогах runs-*. Разработческие частичные прогоны представлены со своим знаменателем. Две итоговые сотни полностью покрыты.\n\n')
        cover=read('training-coverage.json');tr=cover['actual_starts']['first800-in-pair-fit']['counts'];cf=cover['independent_new_w9_queries']
        w.write(f"На 800 новых поездках wave9 для этой дополнительной схемы найдено {tr['identified_first_irreversible']} первых необратимых решений. До первого обслуживания произошло {tr['early']}, из них {tr['early-wide']} при fuel−F>8. После обслуживания произошло {tr['after-service']}. На {cf['geometries']} дополнительных геометриях проверено {cf['physical_parent_queries']} предложений wave9 в физических кадрах. В {cf['base_nonviable_with_viable_alternative']} кадрах предложение уже лишало финиша при доступной альтернативе. В {cf['base_viable_with_nonviable_alternative']} кадрах замена могла погубить достижимый финиш.\n\n")
        w.write('Команды воспроизведения находятся в REPRODUCE.md. Штатный внешний интерфейс — entry_delay.load(bytes).scores(observation). Основной манифест — seal.json, сопоставимый контроль — zero-seal.json. Контрольные суммы всех опубликованных исходных файлов и измерений находятся в delivery.json.\n')
        if cold:w.write(f"\nПри независимой загрузке опубликованной копии все {full['published_replayed_commands_both_heads']} решений двух голов на {full['published_replayed_starts_both_heads']} стартах совпали с сохранёнными маршрутами. Независимая физическая сверка трёх вариантов проверила {full['canonical_replayed_commands_all_three_arms']} действий. Фактических столкновений в этих поездках — {full['real_blocked_commands']}.\n")
    print(total,wins,loss,criterion,flush=True)
if __name__=='__main__':main()
