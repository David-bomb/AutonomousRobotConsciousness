"""M-04. Independent paired counts on the sealed dev ledgers. No network, simulator or selection."""
from scope112 import *
import cutlist112,statistics,math
from collections import Counter
import stageledger112 as audit
ENTRY=Path(__file__);BASE=X/'checks/seed-ledger'/digest(ENTRY)[:10]
GUARD=X/'checks/dispersion-safety'/digest(X/'seedguard112.py')[:10]
ROOT=X/'checks/dispersion'/digest(X/'spread112.py')[:10]
CUT=X/'checks/seed-boundaries'/digest(X/'seedcut112.py')[:10]
INDEX=audit.BASE/'M1.json'
def counts(x):
    return [len(x[k])for k in ('on_path','detour','optional')]
def load(p,h):
    require(p.is_relative_to(X)or p.is_relative_to(F)and p.parts[-2:]==('dev','rides.json'),'dev paths')
    require(permitted(p)and not cutlist112.forbidden(p)and '..'not in p.parts,'scope')
    blob=p.read_bytes()
    require(sha(blob)==h,'file digest')
    return json.loads(blob)
def report(rows,skills):
    z=audit.measure(rows,skills)
    return dict(n=z['n'],classes=counts(z['service']),detours=z['service']['detour'],wins=z['wins'],commands=z['attempts'],
             status=Counter(v['status']for v in rows.values()),bumps=z['bumps'],total=z['rewards'])
def mapset(t,skills):
    v=load(D/t['file'],t['tape'])
    m={r['name']:r for r in v}
    require(len(m)==len(v)==100 and m.keys()==skills.keys(),'coverage')
    a=report(m,skills)
    require(a['n']==t['wins']and a['detours']==t['detours']and a['wins']==t['solved'],'score')
    return m
def pair(left,right,skills):
    d=audit.pair(left,right,skills)
    x=Counter();y=Counter()
    for name in d['lost']:x[right[name]['status']]+=1
    for name in d['gained']:y[left[name]['status']]+=1
    return dict(d,loss_cause=x,former_failure=y)
def identify(t):
    return dict(file=t['file'],weights=t['weights'],tape=t['tape'])
def cross(rows,skills):
    y=[x['n']for x in rows]
    return dict(n=len(y),scores=y,mean=statistics.mean(y),sample_sd=statistics.stdev(y),min=min(y),max=max(y),
        meets=sum(v>=50 for v in y),fraction=sum(v>=50 for v in y)/len(y),
        detours={n:sum(n in x['detours']for x in rows) for n in skills if skills[n]=='detour'})
def cohort(group):
    folder=CUT if group=='cut'else ROOT/group
    anchor=read(INDEX);skills=anchor['skills'];gate=GUARD/(group+'.json');sig=read(gate)
    ref=read(folder/'verified.json');plan=read(folder/'registration.json')['spec']
    require(sig['summary']==digest(folder/'verified.json')and sig['master']['registration']==ref['registration']==digest(folder/'registration.json')and
        sig['master']['cohort']==digest(GUARD/'registration.json'),'sealed cohort')
    models=['archive','rebuilt']if group=='local'else ['fresh']
    seq=['E50','M1']if group=='local'else ['B%02d'%j for j in range(1,13)]+(['D25-65536','D25-131072']if group=='cut'else [])
    scans={};pairdata={};trajectory={};totals={}
    for model in models:
        scan={};every={};refrows={}
        if group=='local':
            for n in seq:
                d=anchor['stages'][n]
                require(d['seal']==digest(D/d['source']),'reference')
                a=read(D/d['source'])['pair']['maps']
                refrows[n]={x['id']:x['former'if model=='archive'else'rebuilt']for x in a}
        final=[];best=[]
        for seed in plan['seeds']:
            p=(folder/model if group=='local'else folder)/str(seed)
            rec=read(p/'observed.json')
            require(rec['hash']==digest(p/'paired.json')and rec['master']==ref['registration'] and
                set(rec['scores'])==set(seq)and rec['terminal']==seq[-1],'reports')
            value={};tapes={};steps={};parents={};previous=None
            for n in seq:
                t=rec['scores'][n];m=mapset(t,skills);tapes[n]=m
                value[n]=dict(**report(m,skills),**identify(t))
                if previous:steps[n]=pair(tapes[previous],m,skills)
                if group=='local'and n=='E50':require(pair(refrows[n],m,skills)['identical']==100,'E50 reference')
                parents[n]=previous
                previous=n
            chosen=max(seq,key=lambda n:value[n]['n']);terminal=seq[-1]
            require(chosen==rec['best'] and value[chosen]['n']-value[terminal]['n']==rec['optimism'],'tie rule')
            a=pair(tapes[chosen],tapes[terminal],skills);b=read(p/'paired.json')
            require(all(a[k]==b[k]for k in ('common','identical')) and all(a[k]==sorted(b[k])for k in ('gained','lost')),'counts')
            meta=rec['record'];details={}
            if group=='local':
                snap=read(p/'frozen.json')
                require(meta['frozen']==digest(p/'frozen.json')and snap['end']==meta['end']and
                        snap['proof']['weights']==value['M1']['weights'],'local material')
                stats=snap['steps']['1024']['steps'];cfg=read(p/'independent/M1-1024/contract.json')
                require(cfg['seed']==seed and cfg['options']['parameter_mask']==[623] and cfg['budget']==1024 and cfg['width']==4 and
                    cfg['config']['initial']==value['E50']['weights']and stats['commands']==meta['end']['commands']>=1024 and
                    stats['groups']*2==meta['end']['updates']==stats['updates'],'M1 work')
                details=dict(work=stats,reference=pair(refrows['M1'],tapes['M1'],skills))
                parents['E50']=anchor['stages']['E50']['parent']
            elif group=='roots':
                parents['B01']='B00';details=dict(teacher=meta['chosen'],pilot=meta['pilot']['gate'],initial=meta['B00']['weights'])
            else:
                parents['B01']='B00';details=meta
            final.append(value[terminal]);best.append(value[chosen])
            scan[str(seed)]=dict(best=chosen,terminal=terminal,advantage=rec['optimism'],scores=value,origin=parents,
                        best_to_end=a,predecessors=steps,observed=digest(p/'observed.json'),**details)
            every[str(seed)]=tapes[terminal]
        summary=ref['results'][model] if group!='cut'else ref
        for k,r in [('terminal',final),('maximum'if group=='cut'else 'best',best)]:
            require(cross(r,skills)==summary[k],'independent distribution '+model+'/'+k)
        totals[model]=dict(terminal=cross(final,skills),maximum=cross(best,skills),
            mean_gap=statistics.mean(x['advantage']for x in scan.values()),
            coverage=Counter(t for x in final for t in x['wins']))
        scans[model]=scan;trajectory[model]=every
    if group=='local':
        pairdata={k:pair(v,trajectory['rebuilt'][k],skills)for k,v in trajectory['archive'].items()}
    item=dict(code=digest(ENTRY),main=digest(INDEX),guard=digest(gate),scope=group,sequence=seq,subjects=scans,same_seed=pairdata,summary=totals,
       limit='Final vs retrospective earliest maximum on the same dev only. No ranking or holdout estimate.')
    print(name(BASE),group,save(BASE/(group+'.json'),item),{m:a['terminal']['scores']for m,a in totals.items()})
def fmt(n):
    return ('%.3f'%n).replace('.',',')
def change(row):
    return '+%d / −%d'%(len(row['gained']),len(row['lost']))
def summary():
    docs={};files={}
    for k in ('local','roots','cut'):
        path=BASE/(k+'.json');v=read(path)
        require(v['main']==digest(INDEX)and v['code']==digest(ENTRY)and v['guard']==digest(GUARD/(k+'.json')),'source')
        docs[k]=v;files[k]=digest(path)
    tables=[('local','archive','M1 от архивной E50'),('local','rebuilt','M1 от новой E50'),('roots','fresh','Свежая B12'),('cut','fresh','D25 от свежей B12')]
    md=['# E-0112 · Изменение seed','',
        'Все измерения относятся к dev E-0018. Строки с M1 меняют seed только у последнего этапа. В двух новых началах seed задаёт инициализацию SARSA и отдельной GRPO. У них собственное расписание. Конечные B12 и D25 — разные срезы одних и тех же двух запусков. Эти группы не объединяются.','',
        'В таблице приведены среднее, выборочное стандартное отклонение и диапазон числа финишей из 100. Максимум вычислен только для оценки влияния выбора снимка. Ничья разрешается в пользу первого этапа в заданном списке. Допуск новых моделей по этим числам не проводился.','',
        '| Что меняли | Число seed | Среднее | Станд. отклонение | Мин. и макс. | ≥50 | Средний максимум | Разница |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,m,desc in tables:
        q=docs[k]['summary'][m];t=q['terminal']
        md.append(f"| [{desc}]({k}.json) | {t['n']} | {fmt(t['mean'])} | {fmt(t['sample_sd'])} | {t['min']}–{t['max']} | {t['meets']}/{t['n']} | {fmt(q['maximum']['mean'])} | {fmt(q['mean_gap'])} |")
    md+=['','## Последний этап при одинаковых seed','',
       'Для каждого родителя сравниваются E50 и M1 с ограничением на колонку 623, порогом 1 024 команды и завершением последней группы из четырёх поездок. В последней колонке дан переход между двумя M1 с одним seed. Различия родителей затрагивают всю предыдущую цепочку.','',
       '| Seed | От архива | К E50, + / − | Команды, группы | От новой | К E50, + / − | Команды, группы | Между M1, + / − |',
       '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for seed,delta in docs['local']['same_seed'].items():
        row=[seed]
        for m in ['archive','rebuilt']:
            q=docs['local']['subjects'][m][seed];work=q['work']
            row.extend([str(q['scores']['M1']['n']),change(q['predecessors']['M1']),f"{work['commands']}, {work['groups']}"])
        md.append('| '+' | '.join(row+[change(delta)])+' |')
    md+=['','## Самостоятельные начала','',
       'Указаны значения от B01 до B12 и оба порога D25. Проверка допуска учителя и охвата R2 использует только учебные карты. Неудача одного из условий препятствует буквальному продолжению исторической процедуры.','',
       '| Seed | Учитель | B01–B12 | D25 на 65 536 и 131 072 | Максимум | Допуск учителя | Охват на 720 896 |',
       '|---:|---|---|---|---|---|---:|']
    for seed,q in docs['cut']['subjects']['fresh'].items():
        start=docs['roots']['subjects']['fresh'][seed]
        require(all(q['scores'][tag]==v for tag,v in start['scores'].items())and q['endpoint']==start['pilot'],'lineage')
        z=[str(q['scores'][n]['n'])for n in docs['cut']['sequence']]
        good='да'if q['endpoint']['gate']else'нет'
        md.append(f"| {seed} | {start['teacher']} | {', '.join(z[:12])} | {', '.join(z[12:])} | {q['best']} ({max(map(int,z))}) | {good} | {q['coverage']}/960 |")
    md+=['','## Стабильность восьми обязательных объездов','',
          'Число успешных seed на каждой карте у заранее заданных конечных снимков.','',
          '| Карта dev | M1 от архива | M1 от новой | B12 | D25 |','|---|---:|---:|---:|---:|']
    cols=[docs[k]['summary'][m]['terminal']for k,m,_ in tables]
    for key in sorted(cols[0]['detours']):
        md.append('| '+key+' | '+' | '.join(f"{r['detours'][key]}/{r['n']}"for r in cols)+' |')
    md+=['','[Регистрация и исходники](../../dispersion-safety/'+GUARD.name+'/registration.json) · [Основной повтор](../../stage-ledger/'+audit.BASE.name+'/M1.md) · [Полные сравнения последнего этапа](local.json) · [B12](roots.json) · [D25 и проверки допуска](cut.json)','']
    h=save(BASE/'report.md','\n'.join(md).encode('utf-8'))
    print(name(BASE),save(BASE/'verified.json',dict(inputs=files,summary=h,scope='same dev, conditional multi-seed sensitivity only')))
if __name__=='__main__':
    group=sys.argv[1]
    require(group in ('local','roots','cut','summary'),'group')
    if group=='summary':summary()
    else:cohort(group)
