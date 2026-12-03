from collections import Counter
from pathlib import Path
import json,shutil,zipfile
from common import HERE,read,write,sha

FILES=('common.py','search.py','features.py','ranking.py','controller.py','geodesics.cpp','joint.dll','build-native.ps1',
    'collect.py','survey.py','data.py','fit.py','terminal.py','terminal_fit.py','terminal_cases.py','terminal-cases.json','cross_validate.py','counterexamples.py','tiny.py','budget_sensitivity.py','budget-sensitivity.json',
    'banks.py','lock_pick.py','physical.py','freeze.py','audit.py','verify_api.py','release.py','mechanism.py','case_example.py','case.md','case-grid.svg','recheck.py','recheck.json','safe_training.py','safe-training.json',
    'plan.md','terminal_plan.md','selection-plan.md','proof.md','weights.json','weights-geometry.json','freeze.json','pick-lock.json',
    'banks.json','exclusion-sources.json','excluded-geometry.txt','pick.jsonl','hold-1.jsonl','hold-2.jsonl','fit-manifest.json',
    'train-order.json','terminal-order.json','terminal-fit.json','tiny-audit.json','counterexamples.json','gradient-cv.json',
    'mechanism.json','audit.json','api-audit.json','certificate-examples.json','changed-actions.json','pick-summary.json','hold-1-summary.json','hold-2-summary.json')
STAGES=('pick','hold-1','hold-2');DIRECTIONS=('N','E','S','W','NE','SE','SW','NW')
def member(z,name,data):
    info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)

def main():
    dest=HERE/'release';dest.mkdir(exist_ok=True)
    for f in FILES:shutil.copy2(HERE/f,dest/f)
    fr=read(HERE/'freeze.json');win=fr['winner'];families=fr['families'];audit=read(HERE/'audit.json');api=read(HERE/'api-audit.json')['counts']
    s={k:read(HERE/(k+'-summary.json')) for k in STAGES};native={k:[json.loads(l) for l in (HERE/(k+'.jsonl')).read_bytes().splitlines()] for k in STAGES}
    service={}
    for k in STAGES:
        service[k]={m:Counter() for m in s[k]['modes']}
        for row in native[k]:
            rk=read(HERE/('trips-'+k)/(row['name']+'.json'))
            for mode,id in rk['chosen'].items():
                trip=rk['routes'][id];z=service[k][mode];z['fuel']+=bool(trip['both'] or trip['first'] and trip['first'][1]=='F')
                z['repair']+=bool(trip['both'] or trip['first'] and trip['first'][1]=='R');z['both']+=trip['both']
    write(dest/'service.json',service)
    surveyed=read(HERE/'survey-first148.json');n=surveyed['counts'];counts=Counter()
    for c in audit['training_panels'].values():counts.update(c)
    times=sorted(r['ms'] for r in surveyed['rows']);nodes=sorted(sum(a[2] for a in r['features']) for r in surveyed['rows'])
    cost={str(p):{'milliseconds':times[int(p*(len(times)-1))],'nodes':nodes[int(p*(len(nodes)-1))]} for p in (.5,.95,.99,1.)}
    write(dest/'survey-summary.json',dict(first148={k:v for k,v in surveyed.items() if k!='rows'},balanced398=counts,cost_quantiles=cost,
        panels=audit['training_panels'],quick={k:v for k,v in read(HERE/'quick-survey.json').items() if k!='rows'}))
    term=read(HERE/'terminal-fit.json')['counts'];tc=read(HERE/'terminal-cases.json')['counts'];small=read(HERE/'tiny-audit.json')['counts'];adversarial=read(HERE/'counterexamples.json')
    mech=read(HERE/'mechanism.json');cv=read(HERE/'gradient-cv.json')['results'];q=audit['counts']
    sensitivity=read(HERE/'budget-sensitivity.json');budget=sensitivity['results']
    def score(k,m):return s[k]['modes'][m]['outcomes'].get('SUCCESS',0)
    def pair(k,a,b):return s[k]['pairs'][a+'/'+b] if a!=b else {'wins':[],'losses':[]}
    def cell(k,m):
        result=pair(k,'wave9',m);return f"{score(k,m)} (+{len(result['wins'])}/−{len(result['losses'])})"
    md=['# Совместимые кратчайшие пути к заправке','',
        f"Замороженный {win} завершил {cell('hold-1',win)} и {cell('hold-2',win)} поездок из 100 на двух новых сотнях. Исходная wave9 завершила {score('hold-1','wave9')} и {score('hold-2','wave9')}. В скобках указаны приобретённые и потерянные финиши на одних и тех же картах.",
        '',f"В сумме получено {sum(score(k,win) for k in STAGES[1:])}/200 против {sum(score(k,'wave9') for k in STAGES[1:])}/200. На первой сотне спасены H2-09 и H4-04, потеряна H3-08. На второй сотне ни один терминальный исход не изменился. Правила, меняющие только доказанно ошибочное направление, дали те же финиши, что wave9. Основной кандидат допускает ранжирование нескольких ещё возможных ходов при f=dF, поэтому на него не распространяется гарантия сохранения прежних финишей. Обе оценки остались ниже целевых 90 из 100.",
        '',f"На отдельной учебной сотне подбора этот вариант дал {cell('pick',win)}. Сравнивали {len(fr['rank'])} заранее заданных конфигураций. После подбора все параметры, код и состав контрольных сравнений зафиксированы до открытия результатов обоих контрольных банков.",
        '','| Правило | Подбор | Сотня 891133701 | Сотня 891133702 | Изменённые поездки в двух сотнях | Достигли F в сотнях |',
        '|---|---:|---:|---:|---:|---|']
    for mode in fr['qualified']:
        changed=sum(len(s[k]['modes'][mode]['changes']) for k in STAGES[1:]);md.append(f"| {mode} | {cell('pick',mode)} | {cell('hold-1',mode)} | {cell('hold-2',mode)} | {changed} | {service['hold-1'][mode]['fuel']}, {service['hold-2'][mode]['fuel']} |")
    md+=['',f"Лучший прежний ход по маске walks — {families['walk-proof']}, с обученным ранжированием — {families['walk-rank']}. Прямое парное сравнение основного кандидата со второй из этих абляций дало "+', '.join(f"+{len(pair(k,families['walk-rank'],win)['wins'])}/−{len(pair(k,families['walk-rank'],win)['losses'])}" for k in STAGES[1:])+'.',
        '',f"В гарантированном режиме safe-01 удалось проверить {sum(len(audit['safe'].get(k+'/safe-01',[])) for k in STAGES[1:])} первых расхождений с wave9 на двух новых сотнях. Для каждого архив подтверждает, что после фактически выбранного wave9 хода до F оставалось больше шагов, чем топлива, а прежний выход был недостижим до исчерпания запаса.",
        '','## Как часто строгая проверка добавляла информацию','',
        f"На исходной панели из 148 учебных геометрий изучены все {n['states']} различные публичные ситуации в выбранном топливном диапазоне, всего {n['action_tests']} допустимых направлений. Обязательные клетки простого пути дали {n['new_exclusions']} новых исключений относительно walks, на {n['states_with_new_exclusion']} снимках {n['maps_with_new_exclusion']} геометрий. Только {n['w9_newly_excluded']} из них касались действия wave9. Ранее walks уже отвергал его в {n['w9_old_excluded']} случаях. Истинное снижение dF сохранилось во всех случаях, поисковый предел оставил {n['unknown']} неопределённых направлений. Дополнительно разрешённые относительно walks направления — {n['added_support']}.",
        '',f"В {mech['counts']['side_dependent_example']} из {mech['counts']['directions']} новых исключений удалось восстановить конкретный ходовой маршрут, для которого короткая связь возникала именно при открытии боковых клеток использованной диагонали. Именованные пути, вынужденные клетки и изменившиеся F/R сохранены в mechanism.json. На примере исходного решения wave9 обязательные клетки предполагаемого пути из 15 ходов открывают путь к F за 14 ходов. [Разбор и схема](case.md)",
        '',f"На более широком учебном наборе из {q['native_training_episodes']} геометрий равномерно отбирались снимки до и после первой станции, чтобы длинное блуждание одной карты не определяло результат. В {counts['states']} проверках простой поиск добавил {counts['new_simple']} исключений к walks, а совместное построение остальных расстояний добавило ещё {counts['new_joint']}. Число дополнительных исключений текущего хода wave9 составило {counts['wave9_simple_extra']} и {counts['wave9_joint_extra']} соответственно. В этой выборке {counts['wave9_wrong']} действий wave9 действительно не уменьшали dF.",
        '',f"На {sensitivity['tested']} различных учебных снимках с незавершённым поиском повторно проверены {sensitivity['screen']['unresolved_actions']} исходных направлений. При лимитах простого/совместного поиска 350/1000, 1500/4000 и 6000/16000 узлов осталось неопределёнными {budget[0]['unresolved']}, {budget[1]['unresolved']} и {budget[2]['unresolved']} направлений. Доказаны невозможными {budget[0]['excluded']}, {budget[1]['excluded']} и {budget[2]['excluded']}. Больший бюджет добавил два исключения, из них одно затронуло wave9. Эти измерения выполнены на учебных картах после заморозки и не использованы для выбора весов. [Протокол чувствительности](budget-sensitivity.json)",
        '','## Что проверяет доказательство','',
        'Для пути длины dF обязательны его вершины и обе боковые клетки каждой диагонали. Путь с петлёй или с уже вынужденным сокращением до станции не может быть настоящим кратчайшим путём. Совместный поиск дополнительно открывает пути, необходимые для остальных числовых показаний F/R на текущей и предыдущей позициях. Положительный результат сопровождается конкретным заполнением всех клеток, на котором четыре расстояния воспроизводятся одновременно. При исчерпании бюджета направление остаётся возможным. Подробные условия приведены в proof.md.',
        '',f"Независимый перебор {small['full_maps']} полных расстановок стен для {small['visible_boards']} маленьких видимых карт проверил {small['gauge_tuples']} различных наборов показаний. Все {small['explicit_joint_certificates']} положительных решений подтверждены BFS на выданных заполнениях. Проверены также {small['equal_distance_cases_retained']} действительно возможных ходов, сохранявших dF, для правила при f=dF+1. Отдельно проверено {api['physical_snapshot_certificates']} свидетельств на реальных учебных снимках.",
        '',f"При целевом поиске получены ещё {len(adversarial['examples'])} различающих маленьких случаев. Для каждого независимо перебраны все 2048 заполнений. В примере с {adversarial['examples'][4]['compatible']} согласованными полными картами простой тест оставил E и SE, а совместный тест и независимый перебор оставили только E. Исходные наблюдения и наборы совместимых действий сохранены в counterexamples.json.",
        '','## Ранжирование и терминальный контроль','',
        f"На четырёх разбиениях по геометрии при пороге 0,16 прежние признаки дали {cv['walk/0.16']['correct']} правильных уменьшений F из {cv['walk/0.16']['states']} неоднозначных снимков. Совместные признаки дали {cv['joint/0.16']['correct']}, с {cv['joint/0.16']['gains']} исправлениями и {cv['joint/0.16']['losses']} новыми ошибками относительно wave9. Это измерение проверяет следующий сигнал датчика. Победителя выбирали по полным поездкам на отдельном банке.",
        '',f"На {term['states']} учебных точках ветвления физически пройдены {term['trips']} полных терминальных продолжений, {term['terminal_actions']} действий после исходных префиксов. Разные первые действия дали различные финишные исходы на {term['discriminating_states']} точках, в том числе на {term['rescuable']} можно было спасти неуспех wave9, а на {term['losable']} потерять финиш базового продолжения. В этих опытах после первого действия всегда действовала исходная wave9.",
        '',f"В {tc['multiple_true_descents']} учебных точках несколько действий действительно уменьшали dF. В {tc['different_returns_of_true_descents']} из них два таких направления дали противоположные финишные исходы. На {tc.get('only_non_descent_finished',0)} точках все истинные спуски проиграли, хотя среди проверенных направлений нашёлся успешный ход без снижения dF. Эти сравнения и первые достигнутые после развилки F/R по каждому пути сохранены в terminal-cases.json.",
        '',f"Независимый регистратор перепроверил {q['native_training_episodes']} базовых учебных поездок, все {q['terminal_branches']} ветвей обучения и "+str(sum(q[k+'_physical_routes'] for k in STAGES))+f" различных полных траекторий подбора и контроля. Пары политик, выбравшие одинаковое действие на каждом посещённом снимке, используют общую физическую запись. Обычный вход scores(view) проверен на всех {api['held_initials']} контрольных стартах и сопоставлен с scores(view,previous). Все {api.get('verified_interventions',0)} реально изменённых действий основного кандидата повторно проверены через этот вход с явной предыдущей парой.",
        '',f"Все три новых банка заранее отделены от {audit['excluded']} прежних геометрий с учётом вращений и отражений, каждая сотня содержит по 25 карт H1–H4. Два контрольных банка используют один генератор. Частоты в специально отобранных учебных ситуациях условны. При отборе использовались только учебные результаты, отдельно от центрального dev и исторических I–III.",
        '','## Файлы и воспроизведение','',
        '`controller.load().scores(view)` возвращает восемь оценок в порядке Move. Для композиции доступен `scores(view, previous)`, для заранее сохранённых абляций — `load(mode=...)`. В Diplom модуль доступен через `importlib.import_module("results.RL90-2steps.geodesics.geodesic-fuel.controller")`. Нужен Python из среды Diplom с установленными NumPy и PyTorch. DIPLOM_ROOT указывает на корень проекта.',
        '', 'В чистой папке можно восстановить состояния из raw.zip. Команды в порядке получения новой реализации: `build-native.ps1`, `python -B banks.py`, `python -B collect.py --new 250`, `python -B survey.py --limit 148 --cap 350 --quota 8 --name survey-first148`, `python -B data.py`, `python -B fit.py`, `python -B terminal.py --cap 192`, `python -B terminal_fit.py`, `python -B lock_pick.py`, `python -B physical.py pick`, `python -B freeze.py`, `python -B physical.py hold-1`, `python -B physical.py hold-2`, `python -B audit.py`, `python -B verify_api.py`. Проверки поиска запускаются через tiny.py и counterexamples.py. Замороженный двоичный файл включён, новая сборка MSVC может отличаться служебной меткой времени.',
        '',f"SHA-256 freeze.json — {sha(HERE/'freeze.json')}. В raw.zip лежат целые учебные и контрольные действия, карты и метки. Поимённые расхождения по каждому режиму и реальные публичные наблюдения при них доступны в changed-actions.json и в исходных поездках. registration.json перечисляет контрольные суммы опубликованных файлов."]
    (dest/'README.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    with zipfile.ZipFile(dest/'raw.zip','w') as z:
        for folder in ('train','supervision','terminal','trips-pick','trips-hold-1','trips-hold-2'):
            for p in sorted((HERE/folder).glob('*.json')):member(z,folder+'/'+p.name,p.read_bytes())
        for name in ('survey-first148.json','quick-survey.json'):member(z,name,(HERE/name).read_bytes())
    with zipfile.ZipFile(dest/'raw.zip') as z:assert z.testzip() is None
    complete=dest/'geodesic-fuel.zip';members=[p for p in sorted(dest.iterdir()) if p.is_file() and p.name not in (complete.name,'registration.json')]
    with zipfile.ZipFile(complete,'w') as z:
        for p in members:member(z,p.name,p.read_bytes())
    with zipfile.ZipFile(complete) as z:
        assert z.testzip() is None and all(z.read(p.name)==p.read_bytes() for p in members)
    reg={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name!='registration.json'};write(dest/'registration.json',dict(files=reg,winner=win,freeze=sha(HERE/'freeze.json')))
    print('release',len(reg)+1,reg['raw.zip'],reg[complete.name],flush=True)
if __name__=='__main__':main()
