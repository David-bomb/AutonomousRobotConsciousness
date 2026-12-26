"""Produce the evidence ledger and human-readable matched final outcomes."""
from collections import Counter
import json
from banks import HERE,save

def read(name):return json.loads((HERE/name).read_bytes())
def lines(name):return list(map(json.loads,(HERE/name).read_bytes().splitlines()))
def main():
    if not (HERE/'train-ceiling.json').exists():
        from ceiling import main as ceiling
        ceiling()
    if not (HERE/'refit-audit.json').exists():
        from reproduce_heads import main as refit
        refit()
    seal=read('freeze.json');n=seal['policy'];sm=read('smoke-summary.json');chosen=read('cal-comparison.json')[n]
    natural={}
    for split in ('original','fit'):
        data=lines(split+'-base.jsonl');natural[split]=dict(n=len(data),success=sum(r['base']['outcome']=='SUCCESS' for r in data),late=sum(bool(r['late_failure']) for r in data),difficult=sum(len(r['difficult']) for r in data),successful=sum(len(r['successful']) for r in data));save(HERE/(split+'-base.summary.json'),natural[split])
    cohorts={t:read(t+'.summary.json') for t in ('reward-fit','advanced','causal','final-causal','teacher-options')};held={s:read('held-'+s+'.audit.json') for s in ('first','second')}
    h={k:q['outcomes'] for k,q in held.items()};wins=[h[k][n]['rescued']-h[k][n]['lost'] for k in ('first','second')]
    transfer=min(wins)>=0 and max(wins)>0
    s='Положительное направление по заранее принятому правилу двух сотен.' if transfer else 'Независимая проверка не подтвердила улучшение по заранее принятому правилу двух сотен.'
    physical=[]
    for split,rep in held.items():
        for item in rep['exceptions']:
            if item['policy']==n:physical.append(dict(bank=split,**item))
    save(HERE/'paired-witnesses.json',physical);epochs={};interventions={}
    for key in ('held-first','held-second','final-causal'):
        pairs=Counter();status=Counter();diff=[]
        for r in lines(key+'.jsonl'):
            sustained=r['runs'][n]['outcome'];one=r['runs'][n+':one']['outcome'];status[sustained]+=1
            token=('both' if one=='SUCCESS' else 'sustained_only') if sustained=='SUCCESS' else ('one_only' if one=='SUCCESS' else 'neither');pairs[token]+=1
            if token in ('one_only','sustained_only'):diff.append(dict(geometry=r['geometry'],group=r['group'],step=r['step'],status=token))
        interventions[key]=dict(pair=pairs,terminal=status,witnesses=diff)
    save(HERE/'one-versus-sustained.json',interventions)
    for k in ('teacher-fit','terminal-value-fit','hybrid-fit','risk-fit','evolution','tree-evolution','frontier-evolution','proof-check'):
        if (HERE/(k+'.json')).exists():epochs[k]=read(k+'.json') if k!='proof-check' else read(k+'.json')['counts']
    results=dict(candidate=n,decision=s,transfer=transfer,both_at_least_90=all(h[k][n]['success']>=90 for k in h),counts=natural,upper_on_training=read('train-ceiling.json')['banks'],augment=read('original-aug.summary.json'),calibration=chosen,held=h,records={k:cohorts[k].get(n) for k in cohorts},heads=epochs,weight_refit=read('refit-audit.json'),
        deployment=dict(smoke=sm['smoke'],physical_actions=sm['actions'],matches=sm['algorithm_matches_reference']),one_versus_sustained=interventions,bank=read('bank-audit.json'))
    save(HERE/'results.json',results)
    md=['# Поздний выбор маршрута по фактическому финишу','',s,'',f'Замороженный кандидат `{n}`. Штатный вызов `terminal_entry.load(selection_bytes).scores(view)` возвращает восемь оценок. Между решениями сохраняются только предыдущие показания F и R. Кэши ускоряют повторные вычисления по тем же входам. Алгоритм определяет позднюю фазу по открытой памяти и признакам родителя wave9.','',
        '| Выборка | Волна 9 | Кандидат | Спасено | Потеряно | Одна замена |','|---|---:|---:|---:|---:|---:|',
        f"| Калибровка | {chosen['parent_success']}/{chosen['n']} | {chosen['success']}/{chosen['n']} | {chosen['rescued']} | {chosen['lost']} | — |"]
    for k in ('first','second'):
        q=h[k];c=q[n];one=q[n+':one'];md.append(f"| Новая сотня {1 if k=='first' else 2} | {q['parent']['success']}/100 | {c['success']}/100 | {c['rescued']} | {c['lost']} | {one['success']}/100 (+{one['rescued']}/−{one['lost']}) |")
    causal=cohorts['final-causal'];c=causal[n]['all'];one=causal[n+':one']['all'];md+=['',f"На закреплённых поздних префиксах волна 9 финишировала в {causal['parent']['all']['success']} из {c['n']} случаев. Замороженный `{n}` при повторном выборе дал {c['success']} финишей (+{c['rescued']}/−{c['lost']}), при однократной замене — {one['success']} (+{one['rescued']}/−{one['lost']})."]
    cfg=seal['config'];kind=cfg.get('type') if isinstance(cfg,dict) else None
    if kind=='effect':
        fn=read('effect-fit.json')['features'];parts=[];labels={'goal_chebyshev':'максимум горизонтального и вертикального расстояния до B','posterior_fit':'доля согласующихся с датчиками возможных карт','health_slack':'запас ходов по исправности сверх показания R','teacher_viable_gain':'разность предсказанной жизнеспособности двух действий'}
        for rule in cfg['rules']:parts.append(' и '.join(f"{labels.get(fn[i],fn[i])} {'≤' if left else '>'} {round(bound,5)}" for i,bound,left in rule))
        md+=['',f"В этом варианте направление предлагает `{cfg['head']}`. Правило, обученное на 157 первых расхождениях парных поездок, допускает замену при выполнении условия «{' или '.join(parts)}»."]
        if any(fn[i]=='goal_chebyshev' for rule in cfg['rules'] for i,_,_ in rule):md+=['','Ограничение на B измеряет его смещение на карте. Поправка действует, пока открытая память ещё не даёт гарантированного пути к финишу.']
    elif kind=='frontier':md+=['',f"Кандидат заново выбирает целую достижимую границу разведки. Он взвешивает девять вариантов продолжения с учётом расстояния до выхода, остановки на станции и расхода запасов. Исполняется первый шаг выбранного маршрута, когда минимальный запас сверх показания станции не превышает {cfg['gap']}."]
    md+=['',f"В первой полной сотне действия изменились в {h['first'][n]['edited']} поездках, во второй — в {h['second'][n]['edited']}. Первая поправка произошла до фактического посещения обоих типов станций соответственно в {h['first'][n].get('first_edit_before_both_visits',0)} и {h['second'][n].get('first_edit_before_both_visits',0)} поездках. Счётчики посещений использовались при аудите."]
    if physical:
        md+=['','## Поездки с изменившимся финишем','']
        for ex in physical:
            t=ex['first_edit'];moves=ex['first_moves'];md.append(f"- `{ex['name']}`. На шаге {t['step']} при запасах {t['stock'][0]} топлива и {t['stock'][1]} исправности контроллер выбрал {moves[1]} вместо {moves[0]}. Вектор до B был {tuple(t['goal_delta'])}. Исход волны 9 — {ex['parent']} за {ex['parent_steps']} шагов, исход кандидата — {ex['status']} за {ex['steps']} шагов. Всего заменено {ex['changes']} действий.")
    proof=read('cal-comparison.json').get('proof-strict');
    if proof:md+=['',f"Строгая проверка невозможности финиша с выбранного базового хода сработала как вмешательство в {proof['edited']} из {proof['n']} полных калибровочных поездок. Смягчённые границы, изученные в `cal-gated.jsonl`, меняли больше действий и иногда теряли прежние финиши."]
    checks=epochs.get('proof-check');
    if checks:md+=['',f"В прямой учебной проверке оптимистичная карта распознала {checks['proved_last']} из {checks['last']} действительно необратимых первых ходов. Среди {checks['states']} проверенных состояний она ошибочно объявила невозможными {checks['false_proofs']} допустимых действий. Проверено {checks['known_next_view']} предсказанных следующих наблюдений, расхождений {checks.get('incorrect_next_view',0)}."]
    ceilings=results['upper_on_training'];md+=['','## Предел поздней поправки на обучающих поездках','',
        'Для каждого отказа волны 9 установлена последняя точка, из которой ещё существовал финиш по полной карте. Если условия первого вмешательства ни разу не наступили к этой точке, последующая смена политики уже не могла спасти поездку. В таблице каждый потенциально спасаемый отказ оптимистично засчитан как финиш.','',
        '| Банк | Исходные финиши | Возможный максимум после фактического посещения обоих типов | Возможный максимум после открытия обеих окрестностей | Возможный максимум при дополнительном условии B в пределах восьми клеток по обеим осям |','|---|---:|---:|---:|---:|']
    for label,d in ceilings.items():md.append(f"| {label} | {d['success']}/{d['n']} | {d['upper_after_actual_both']}/{d['n']} | {d['upper_public_station_coverage']}/{d['n']} | {d['upper_public_and_near_B']}/{d['n']} |")
    md+=['',f"В поисковых сериях, завершённых досрочно, сохранены все законченные поездки. `ordinary-train.jsonl` содержит {len(lines('ordinary-train.jsonl'))} полных стартов, `full-option-fit.jsonl` — {len(lines('full-option-fit.jsonl'))}, `option-paired.jsonl` — {len(lines('option-paired.jsonl'))}. Для подбора весов вариантов границы использованы {read('frontier-evolution.json')['n']} уникальных геометрий. В `cal-comparison.json` указано, сколько карт прошёл каждый кандидат до промежуточного отбора."]
    md+=['','## Обучение и ограничения','',f"В исходном диагностическом интервале сохранены {natural['original']['n']} поездок wave9, в дополнительном учебном интервале {natural['fit']['n']}. Первую необратимую позднюю ошибку установили соответственно на {natural['original']['late']} и {natural['fit']['late']} картах. От каждой последней спасаемой точки собраны также более ранние физические префиксы. Контрольные успешные состояния подбирались по запасам и показаниям. На 180 успешных геометриях выполнены допустимые возвратные поездки до края запаса. Для 36 таких состояний волна 9 потеряла финиш, хотя полнокартный учитель ещё мог его достичь.",'',
        'Каждый выигрыш и каждая потеря относятся к полному физическому продолжению до B, исчерпания запасов или лимита. Одна замена применяется при первом отличии действий, затем управление навсегда получает родитель. В устойчивом варианте контроллер заново выбирает действие по обычному наблюдению на каждом шаге. Количество префиксов и число различных геометрий отчёт различает, поскольку несколько префиксов одной карты связаны.','',
        'Модели ранжирования проверяли стоимость маршрутов с топливом и ремонтом в возможных продолжениях открытой карты, направление неизведанной части и разные цели для выбора границы разведки. Веса маршрутов подбирались по физической бинарной награде и штрафу за потерю ранее успешной геометрии. Для отдельной оценки опций собраны 895 фактических терминальных меток в 183 общих состояниях. Гибридная голова получила 778 состояний продолжения и 75 развилок с противоположными физическими исходами. Учитель давал вспомогательные метки только на обучении.','',
        'На 17 дополнительных последних спасаемых состояниях один шаг полнокартного учителя дал 1 финиш, восемь шагов дали 2, двадцать четыре дали 9, движение до следующего обслуживания дало 8 и полное управление дало 17. Все 17 успешных контролей сохранились. На 68 поздних префиксах закрытые поездки гибридной политики добавили 6 финишей без потерь, одна её замена добавила 2. Исходная широкая модель actor-mixed добавила 11 и потеряла 2 на префиксах, а в 200 полных калибровочных стартах добавила 3 и потеряла 10.','',
        f"Кандидат зафиксирован {seal['frozen_utc']} до двух новых сотен с seed 791128701 и 791128702. Все 200 геометрий уникальны и исключены из 14 400 прежних учебных геометрий. Итоговое правило требовало неотрицательную парную разность на обеих сотнях и положительную хотя бы на одной. Ограниченные размеры выборок и единичные расхождения не позволяют надёжно оценить небольшой эффект на будущей популяции.",'',
        '## Воспроизведение','',
        'Запускайте команды из корня Lab с Python среды Diplom. Исходные три банка расположены в `results/E-0016` и перечислены в `banks.py`. В `DIPLOM_ROOT` можно задать другой корень Diplom. Для пересборки нативных модулей предусмотрены `build.cmd`, `frontier_build.cmd`, `conditional_build.cmd` и `proof_build.cmd`. Готовые DLL входят в поставку.','',
        '1. `banks.py` фиксирует интервалы и новые банки. `collect.py original` и `collect.py fit --limit '+str(natural['fit']['n'])+'` формируют базовые маршруты. `augment.py original --limit 180` формирует пары с легальными детурами.',
        '2. `trials.py pilot pilot`, `train_returns.py fit`, `train_returns.py evolve`, `tree_evolve.py`, `teach.py`, `fit_value.py`, `fit_actor.py` и `fit_risk.py` воспроизводят генерацию и обучение голов. JSONL с физическими траекториями и сохранённые массивы обучения позволяют проверять обучение независимо от повторного сбора.',
        '   `reproduce_heads.py` воспроизводит четыре головы из точных сохранённых массивов, включая те, которые собирались до завершения параллельного сбора новых карт. Скрипт сравнивает каждый тензор весов с поставленным файлом во временном каталоге.',
        '   `train_effect.py` восстанавливает допуски из `causal.jsonl` и `ordinary-train.jsonl`. В `effect-train.json` сохранены геометрия, момент первого отличия и знак терминального эффекта, в `effect-data.npz` лежат наблюдаемые признаки. `fit_frontier.py` подбирает веса вариантов границы, исходный снимок его оценок записан в `frontier-evolution.json`.',
        '3. `experiments.py` принимает банк, имя файла результатов и названия опций. `advanced-anchors.json` фиксирует точный состав учебных продолжений. `teacher_options.py` раздельно проверяет длительность идеальной подсказки. Файлы `cal-*.jsonl`, `ordinary-train.jsonl`, `full-option-fit.jsonl` и `option-paired.jsonl` сохраняют все рассчитанные выигрыши, проигрыши и траектории. `choice.json` хранит полное калибровочное ранжирование и правило заморозки.',
        f'4. В чистом каталоге результата запускайте `experiments.py first held-first {n} --one` и `experiments.py second held-second {n} --one` с существующей заморозкой. `validate.py held-first held-second` заново исполняет все различные траектории. `smoke.py` сверяет независимую штатную точку входа на всех 100 поездках первого банка.',
        f"5. При повторном аудите должно совпасть {sm['actions']} выбранных действий на первом учебном банке, контрольная сумма набора — `{sm['smoke']}`. Общий перечень зависимостей и DLL указан в `seal.json`, полный список исходных данных и их SHA-256 — в `delivery.json`.",'']
    (HERE/'README.md').write_text('\n'.join(md),encoding='utf8');print(n,s,flush=True)
if __name__=='__main__':main()
