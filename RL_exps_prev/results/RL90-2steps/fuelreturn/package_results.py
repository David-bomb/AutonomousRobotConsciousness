"""Bundle the frozen behavior, experiment receipts and negative training arms."""
import json,shutil,zipfile
from itertools import islice
from pathlib import Path
from runtime import HERE,ROOT,bank,save
from run import metrics
from analysis_support import read,ledger,compare,checksum

def rows_for(split,chosen):
    if split in ('fit','pick'):
        ctrl=[z['results'][0] for z in ledger('control-'+split+'.jsonl')]
        end=[z['results'][chosen] for z in ledger('selection-'+split+'.jsonl')]
        return [ctrl,end],['control','full']
    items=ledger('reported-'+split+'.jsonl')
    return [[z['results'][j] for z in items] for j in range(4)],['control','early','late','full']
def summarize():
    chosen=read('freeze.json')['selection'];report={};failed={}
    maps={k:bank(k) for k in ('fit','pick','A','B','dev')}
    bankhashes={k:{r['geometry'] for r in rows} for k,rows in maps.items()}
    geometry_overlap={a+'/'+b:len(bankhashes[a]&bankhashes[b]) for i,a in enumerate(bankhashes) for b in list(bankhashes)[i+1:]}
    import numpy as np
    training=set(np.load(HERE/'gate-data.npz')['hashes'])
    gate_overlap={k:len(v&training) for k,v in bankhashes.items()}
    for split in bankhashes:
        arrays,modes=rows_for(split,chosen);report[split]={}
        for k,table in zip(modes,arrays):
            report[split][k]=dict(metrics=metrics(table),**compare(arrays[0],table))
            report[split][k]['tier']={tier:metrics([s for r,s in zip(maps[split],table,strict=True) if r['tier']==tier])['success']
                                      for tier in ('H1','H2','H3','H4')}
        failed[split]=[dict(name=r['name'],geometry=r['geometry'],control=a['outcome'],full=b['outcome'],first_f=b['first_f'],
            first_r=b['first_r'],handover=b['activated'],first_change=b['first_change'],steps=b['steps'])
            for r,a,b in zip(maps[split],arrays[0],arrays[-1],strict=True) if a['outcome']!='SUCCESS' or b['outcome']!='SUCCESS']
    save(HERE/'scores.json',dict(chosen=chosen,scores=report,overlap=geometry_overlap,extra_supervised_training_overlap=gate_overlap))
    save(HERE/'failures.json',failed)
    prior={}
    for split,folder in [('A','reserve-a'),('B','reserve-b'),('dev','dev')]:
        directory=HERE.parent/'survey/action-search/path-head-phase'/folder;matches=0
        for z in ledger('reported-'+split+'.jsonl'):
            origin=directory/(z['name']+'.13.json')
            if not origin.exists():continue
            before=json.loads(origin.read_bytes());now=z['results'][0]
            assert bytes(map(int,now['actions'])).hex()==before['actions'] and z['geometry']==before['geometry']
            assert now['outcome']==before['outcome'] and now['activated']==before['activated']
            matches+=1
        prior[split]=matches
    save(HERE/'archive-reference-check.json',prior)
    return report
def write_report(data):
    text=['# Выбор маршрута после первой станции','Замороженный контроллер выбирает один из восьми ходов по текущему штатному наблюдению и двум предыдущим расстояниям. Контрольная линия использует path-head 13 до передачи управления и release_phase после неё. Все зачётные поездки начинаются в A с исходными ресурсами. Топливо тратится каждый ход, исправность каждый второй ход.','## Физические результаты',
        '| Набор | Контроль | Полная политика | Успехи после фактического первого сервиса | Успехи после активации | Спасено / потеряно |',
        '|---|---:|---:|---:|---:|---:|']
    for key,name in [('fit','Обучение'),('pick','Выбор по train'),('A','Резерв A'),('B','Резерв B'),('dev','Общий dev')]:
        a=data[key]['control']['metrics'];b=data[key]['full']['metrics'];pair=data[key]['full']['paired']
        text+=[f"| {name} | {a['success']}/{a['n']} | {b['success']}/{b['n']} | {b['contact_success']}/{b['contact']} | {b['late_success']}/{b['late']} | +{pair['gain']} / −{pair['loss']} |"]
    from math import comb
    gains=sum(data[k]['full']['paired']['gain'] for k in ('A','B'));losses=sum(data[k]['full']['paired']['loss'] for k in ('A','B'))
    different=gains+losses;p=min(1.,2*sum(comb(different,j) for j in range(min(gains,losses)+1))/2**different)
    text+=['',f'На двух заранее зарегистрированных резервах вместе получено {gains} спасений и {losses} потерь. Двусторонний точный парный тест по несовпадающим исходам даёт p = {p:.3f}.']
    text+=['','В знаменателе фактического первого сервиса стоят поездки с заездом хотя бы на одну F или R. Активация означает первый вызов поздней фазы, включая случаи с уже известным допустимым выходом до второго обслуживания. Знаменатель может различаться между политиками.','## Одинаковый вход в позднюю фазу',
        '| Набор | Контроль | Только поздняя поправка | Входов с общей предысторией | Спасено / потеряно после общего входа |',
        '|---|---:|---:|---:|---:|']
    for key in ('A','B','dev'):
        a=data[key]['control']['metrics'];b=data[key]['late']['metrics'];p=data[key]['late']['same_late_entry']
        text+=[f"| {key} | {a['success']}/{a['n']} | {b['success']}/{b['n']} | {p['n']} | +{p['gain']} / −{p['loss']} |"]
    text+=['','Позднюю поправку проверяли с неизменившейся последовательностью физических действий до первого включения фазы. Отдельный файл scores.json содержит полные сравнения, группы F-first и R-first, число изменений до первого физического контакта и поездки, завершённые без R.',
        '## Обучение и решение','После раскрытия первой станции при малом запасе шкала действий объединяет оценки градиента PathHead и SensorImage, геометрические верхние и нижние границы и показание предыдущей клетки. Основной поздний выбор относится к ситуации, когда раскрытые дороги уже исчерпали безопасную разведку. Для каждого доступного выхода из раскрытой области оцениваются варианты длины оставшегося пути к B. Они взвешиваются по совместимости видимых дорог и станций с возможными стартами и сервисными парами учебного генератора. Варианты оценены по реальному числу завершений на train. Ещё одна проверка исключает ход с физически невозможным продолжением даже при открытых неизвестных дорогах.',
        'На fit200 поздний выбор подхода к B сам по себе поднял счёт со 153 до 163 при тех же 166 входах в позднюю фазу. Геометрическая шкала, использующая доступный запас и длину подхода, достигла 162 на тех же картах. Разница между этими двумя вариантами составила один финиш. Отдельное переключение сервисного градиента дало 157, а одна проверка физической невозможности дала 154.',
        'Между вариантами выбраны максимальные терминальные успехи на отдельных 100 train, затем минимальная сумма ходов. Варианты планов, двоичные библиотеки, веса и хеши зависимостей зафиксированы до собственного первого запуска на A/B и dev. Общие A/B ранее использовались в исследовании для других политик. Официальные I–III и старая confirmation закрыты для этой работы.',
        '## Границы и неудачные варианты','На 200 учебных картах истинный маршрут через F без посещения R существовал на 62. Контроль не завершил 12 из этих 62. В 46 реальных поездках, достигших F первой, в этот момент сохранялся выход до ремонта. Агрессивная попытка прямого выхода создавала до шести финишей без R, но худший вариант потерял одиннадцать прежних финишей и спас один. Первая группа фиксированного возврата к F остановлена после 35 полных карт. Все 15 вариантов потеряли от двух до десяти успехов и не спасли ни одного. Сохранены и 16 завершённых карт предварительного сравнения старых поздних голов.',
        'Учебный учитель локализовал первые необратимые решения в 47 контрольных отказах. Они распределились на 22 до первого физического сервиса, 10 после одной R, 2 после одной F и 13 после обоих типов. Факт вывода 3×3 около маркера служит наблюдаемым признаком для сервисной поправки. На fit она один раз сработала до физического заезда на станцию, обе политики завершили эту поездку с пустым баком.',
        'Отдельная нейросеть училась предсказывать длину пути от границы разведанной области к B по 35 170 примерам из 1 800 других учебных карт, включая 3 471 валидационный пример. Ошибка Брайера для доступности B за 60 ходов составила 0,163. Лучший вариант применения этой сети на физических fit200 спас 12 поездок, потерял две и завершил 163. Финальная голова выбрана по отдельным pick100. Её веса используют априорные свойства учебного распределения и формат с двумя F и двумя R. Числа на A/B и dev описывают эти конкретные наборы.',
        '## Воспроизведение','Для композиции импортируйте fuel_policy.load() из этого каталога. scores(view, previous) возвращает восемь оценок в порядке tuple(Move), выбирается первый максимум. Через adjust(view, previous, base_scores, late) можно передать уже вычисленные оценки исходной политики. load_late() ограничивает изменения поздними состояниями. Перед первым ходом previous равен (None, None), затем это два действительных показания предыдущего наблюдения.',
        'Интерфейс step_controller.load().scores(view) вызывается один раз за ход. Адаптер сохраняет два предыдущих показания и вычисляет ту же замороженную шкалу. Его поведение проверяется параметром --single в reproduce.py.',
        'Штатная поставка использует собственную фиксацию формулы path-head 13 и конкретного файла path-head.pt. Все восемь вещественных оценок совпали с исходной survey.search.early на 780 наблюдениях из 32 учебных карт. Выходные траектории контроля дополнительно сверены с ранее сохранёнными исходными записями.',
        'Из корня Diplom повторный прогон штатной точки входа выполняется командой `venv\\Scripts\\python.exe -B results/RL90-2steps/fuelreturn/reproduce.py dev --workers 2`. Для нового терминального журнала используйте `run.py frozen dev --from-weights weights.json --unshared --label local-replay --workers 2` из той же поставки. Файлы freeze.json, scores.json, physics-audit.json и исходные записи содержат проверяемые привязки.']
    audit=read('physics-audit.json')
    text.append(f"Независимая реализация физики сверила {audit['episodes']} журнальных поездок, {audit['unique']} различных траекторий и {audit['steps']} записанных действий. Совпали позиции, остатки ресурсов, оба первых физических контакта, количества заправок и ремонтов и терминальные статусы.")
    lines=[]
    for line in text:
        if not line:continue
        if lines and not (line.startswith('|') and lines[-1].startswith('|')):lines.append('')
        lines.append(line)
    (HERE/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
def package():
    scores=summarize();write_report(scores)
    out=HERE/'export';out.mkdir(exist_ok=True)
    direct=[p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.cpp','.cmd','.dll','.pt','.json','.md','.npz','.jsonl')]
    for p in direct:shutil.copy2(p,out/p.name)
    with zipfile.ZipFile(out/'banks.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for split in ('fit','pick','A','B','dev'):
            z.writestr(split+'.jsonl',''.join(json.dumps(r,separators=(',',':'))+'\n' for r in bank(split)))
        with (ROOT/'results/E-0016/sequence/spatial/large.jsonl').open('rb') as stream:
            z.writestr('frontier-training.jsonl',b''.join(islice(stream,1100,2900)))
    files={p.name:dict(bytes=p.stat().st_size,sha256=checksum(p)) for p in out.iterdir() if p.is_file() and p.name!='catalog.json'}
    save(out/'catalog.json',dict(files=files,location=str(ROOT/'results/RL90-2steps/fuelreturn'),frozen=files['freeze.json']['sha256']))
if __name__=='__main__':package()
