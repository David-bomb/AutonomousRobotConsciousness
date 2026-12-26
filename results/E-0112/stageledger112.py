"""VH-01. Join actual train counters with paired dev outcomes. Read-only with respect to the learners.
Report the main lane and side parents explicitly. No candidate selection or new policy calls.
"""
from scope112 import *
import cutlist112
from collections import Counter
import math
ENTRY=Path(__file__);BASE=X/'checks/stage-ledger'/digest(ENTRY)[:10]
ROOT=X/'checks/roots/8012b7cfef/B12'
GRAPH=X/'checks/live-chain'/digest(X/'chainbook112.py')[:10]
PAIRS=X/'checks/historical-pairs'/digest(X/'retro112.py')[:10]
TRUNK=X/'checks/trunk'/digest(X/'encodercheck112.py')[:10]
ORDER='B12 D25 W28 A26 R28 R34 S37 H29 H33 X23 X32 S38 R39 L38 R40 D43 R43 W44 R44 W45 R45 T46 R46 A47 R47 S47 R48 W48 N49 RN49 U46 E50 M1'.split()
def load(path,d=None):
    if d:require(digest(path)==d,'sealed source '+name(path))
    return read(path)
def panel(p,sig):
    raw=load(p,sig['tape']);by={x['name']:x for x in raw}
    require(len(by)==len(raw)==100 and all(t.startswith('e18-dev-')for t in by),'panel identity')
    require(all(r['steps']==len(r['commands'])>0 and (r['status']=='SUCCESS')==bool(r['success']) and
        (.85<=r['actual_return']<=1. if r['success']else r['actual_return']==0.)for r in raw),'ledger')
    require(all(sum(r[t] for r in raw)==sig[u] for t,u in [('steps','steps'),('bumps','bumps'),('success','wins')]),'panel totals')
    return by
def specs(p):
    rows=p['maps'];s={r['id']:('optional' if r['skill']=='other'else r['skill'])for r in rows}
    require(len(rows)==len(s)==100 and Counter(s.values())=={'optional':15,'detour':8,'on_path':77},'strata')
    return s
def measure(a,skills):
    win={t for t,r in a.items()if r['success']}
    return dict(n=len(win),attempts=sum(r['steps']for r in a.values()),bumps=sum(r['bumps']for r in a.values()),
        rewards=math.fsum(r['actual_return']for r in a.values()),wins=sorted(win),service={k:sorted(t for t in win if skills[t]==k)for k in ('optional','on_path','detour')})
def pair(left,right,skills):
    require(left.keys()==right.keys()==skills.keys(),'shared IDs')
    preserved=[];extra=[];lost=[];pos={};same=0
    for t in sorted(left):
        u,v=left[t],right[t];a,b=u['commands'],v['commands']
        i=next((i for i,(l,r)in enumerate(zip(a,b),1)if l!=r),None)
        require(i is not None or a==b,'prefix terminal')
        if i is None:
            require(all(u[c]==v[c]for c in ('success','status','actual_return','bumps','steps','refuels','repairs','services')),'same commands')
        else:pos[t]=i
        if u['success']and v['success']:preserved.append(t)
        if u['success']<v['success']:extra.append(t)
        if u['success']>v['success']:lost.append(t)
        same+=len(a)if i is None else i-1
    return dict(common=len(preserved),gained=extra,lost=lost,identical=100-len(pos),first=pos,shared_initial_actions=same)
def evidence(k,actor,proof):
    home=X/actor['home'];tag='' if k in ORDER[12:]else actor['tag'];folder=home/'A'/tag
    score=read(folder/'score.json');require(score['weights']==actor['weights'],'A signature')
    peer=home/'B'/tag
    require(score==read(peer/'score.json')and digest(peer/'dev.json')==score['tape'],'B signature')
    q=panel(folder/'dev.json',score)
    if k=='B12':
        doc=ROOT/'verified.json';meta=read(doc)
        hist=read(ROOT/'archived/score.json');before=panel(ROOT/'archived/dev.json',hist)
        cmp=meta['paired']['archived'];former=hist['weights']
        require(meta['scores']['own']['wins']==score['wins'],'own anchor')
    else:
        doc=PAIRS/'points'/(k+'.json');detail=load(doc,proof['results'][k]['evidence']);cmp=detail['pair']
        former=detail['historical']['tensors'];before={row['id']:row['former']for row in cmp['maps']}
        require(detail['current']['weights']==score['weights'] and detail['current']['tape']==score['tape']and
            detail['current']['receipt']==digest(home/'verified.json'),'transfer')
        require(all(all(q[r['id']][z]==v for z,v in r['rebuilt'].items()) for r in cmp['maps']),'new physical record')
    grid=specs(cmp);difference=pair(before,q,grid)
    require(difference['common']==cmp['common'] and difference['identical']==cmp['identical'] and
        all(difference[l]==sorted(cmp[l])for l in ('gained','lost')) and
        all(row['first']==difference['first'].get(row['id']) for row in cmp['maps']),'historical contrast')
    return q,grid,dict(source=name(doc),seal=digest(doc),tape=score['tape'],archived=measure(before,grid),own=measure(q,grid),
        comparison=difference,archived_tensors=former,weights=score['weights'],same_weights=score['weights']==former)
def digits(n):
    return f'{n:,}'.replace(',',' ')
def md(level,full,h):
    link=lambda p:'../../../'+p.removeprefix('results/E-0112/')
    txt=['# E-0112 · Аудит по этапам до '+level,'',
        'Одна жадная поездка на каждой из 100 карт dev E-0018. Строка показывает общую оценку двух совпавших копий. Та же сотня ранее участвовала в выборе моделей. Переносимость на другие карты здесь не измеряется.','',
        'Путь построен с изменёнными условиями после отказов исходной процедуры. Архивная политика остаётся отдельным эталоном. Поэтапные отличия включают влияние всех предков.','',
        '## Финиши и поведение','',
        'Буквы и числа в имени обозначают политику. Колонки «Новые» и «Потеряны» сравнивают новую политику с архивной на том же этапе. Последняя колонка сравнивает её с собственным предком по весам. У E50 дополнительно участвует учитель U46.','',
        '| Политика | Предок | Архив | Повтор | Объезды из 8 | Общие победы | Новые | Потеряны | Совпало поездок | К предку, + / − |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,t in full.items():
        b=t['archived'];r=t['own'];c=t['comparison'];v=t.get('predecessor')
        motion='—'if v is None else f"+{len(v['gained'])} / −{len(v['lost'])}"
        txt.append(f"| [{k}]({link(t['source'])}) | {t['parent']} | {b['n']} | **{r['n']}** | {len(r['service']['detour'])} | {c['common']} | {len(c['gained'])} | {len(c['lost'])} | {c['identical']} | {motion} |")
    txt.extend(['','## Бюджеты','',
        'Если задан порог команд, последняя группа завершается целиком. В B12 указан расход самого блока с покрытием обязательных карт. У A26 сохранены накопленные счётчики W28 и продолжения. Строки с синтезом показывают перенос параметров без обучения.','',
        '| Этап | Seed | Порог | Команды среды | Группы | Обновления | Строки в батчах | Ходы dev | Удары dev |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for k,t in full.items():
        e=t['counters'];a=t['own']
        budget=digits(t['budget'])+{'commands':' ком.','groups':' ком.','updates':' обн.','transform':' (синтез)'}[t['unit']]
        body=' | '.join(digits(e[f])if f in e else '—'for f in ('commands','groups','updates','draws'))
        txt.append(f"| {k} | {t['seed']or '—'} | {budget} | {body} | {digits(a['attempts'])} | {digits(a['bumps'])} |")
    txt.extend(['',f"[Полный расчёт]({level}.json) · [Родители и хеши]({link(name(GRAPH/(level+'.json')))}) · [Журнал аудита](../../../../../docs/tasks/audit_journal.md)",'',
        'SHA-256 расчёта '+chr(96)+h+chr(96)+'.'])
    return ('\n'.join(txt)+'\n').encode()
def run(level):
    require(level in ('S38','M1'),'end')
    report=read(PAIRS/(level+'.json'))
    graph=load(GRAPH/(level+'.json'),report['chain'])
    require(graph['through']==level and set(report['results'])==set(ORDER[1:ORDER.index(level)+1]),'completeness')
    board={};traces={};skills=None
    for k in ORDER[:ORDER.index(level)+1]:
        a=graph['actors'][k];home=X/a['home'];parent=a['parent_name']
        current,s,row=evidence(k,a,report)
        if skills is None:skills=s
        require(skills==s,'consistent service category')
        counters=dict(a['end'])
        if k=='B12':
            start=read(home/'A'/a['tag']/'contract.json')['start']
            counters={z:a['end'][z]-start[z]for z in ('commands','updates')}
        if parent in traces:row['predecessor']=pair(traces[parent],current,s)
        else:require(k=='B12','observed parent '+k)
        if a['unit']=='groups':require(counters['commands']>=a['budget']and counters['updates']==2*counters['groups'],'GRPO budget')
        if a['unit']=='updates':require(counters['updates']==a['budget'],'prep budget')
        row.update(parent=parent,budget=a['budget'],unit=a['unit'],seed=a['seed'],counters=counters,signature=a['key'])
        board[k]=row;traces[k]=current
    footer={}
    if level=='M1':
        tr=TRUNK/'M1.json';u=read(tr)
        require(u['checks']['M1-1024']['whole']==board[level]['weights'],'frozen trunk')
        footer=dict(encoder=digest(tr),final=digest(X/'late/M1/durable.json'),target=board[level]['own']['n']>=50)
    result=dict(graph=report['chain'],pairs=digest(PAIRS/(level+'.json')),code=digest(ENTRY),stages=board,skills=skills,**footer)
    page=BASE/(level+'.md');h=save(BASE/(level+'.json'),result);save(page,md(level,board,h))
    print(name(page),h,len(board),[(k,v['own']['n'])for k,v in board.items()])
if __name__=='__main__':run(sys.argv[1])
