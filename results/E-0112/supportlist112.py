"""H-12. Bind all 240 pilot IDs and distinguish missing journeys from unconfirmed shapes."""
from scope112 import *
import cutlist112
import corridor112 as c,bankledger112 as coverage
from collections import Counter,defaultdict
HERE=Path(__file__);BASE=X/'checks/pilot-register'/digest(HERE)[:10]
def prepare():
    board=coverage.signed(coverage.BASE,'inventory.json');q=coverage.BASE/'pool.json'
    require(digest(q)==board['detail'],'bank classification')
    info=read(q)
    pool=coverage.authors.training('inventory')['best']
    labels=c.service.SIDE/'eligibility.json';control=read(c.service.SIDE/'verified.json')
    require(control['cert']==digest(labels)and board['inventory']==sha(pack(pool)),'control')
    allowance=read(labels);pilot=set(allowance['pilot']);shapes=set(allowance['shapes'])
    rows={r['task_id']:r for r in coverage.rules.curriculum()['family']['native']}
    require(len(pilot)==240 and len(rows)==960 and pilot<=rows.keys()==info.keys(),'pilot scope')
    files=[HERE,Path(cutlist112.__file__),Path(c.__file__),Path(coverage.__file__),Path(c.service.__file__),
        X/'layout/verified.json',X/'inventory/verified.json',coverage.BASE/'inventory.json',q,labels,c.service.SIDE/'verified.json']
    record={};counts=defaultdict(Counter)
    for k,row in rows.items():
        w=info[k];line=dict(name=row['name'],family=row['family'],pilot=k in pilot,category=w['category'])
        stat=counts[line['family']]
        if k not in pool:
            line.update(state='absent');stat.update(missing=1,pilot_missing=int(k in pilot))
        else:
            t=pool[k];require(sha(pack(t['record']))==w['selected']['path'],'journey')
            shape=c.service.shape(c.narrow(c.service.Arena(row),t['record']));approved=shape in shapes
            line.update(state='approved' if approved else 'withheld',shape=shape,source=t['source'])
            stat.update(winners=1,approved=int(approved),withheld=int(not approved),
              pilot_approved=int(approved and k in pilot),pilot_withheld=int(not approved and k in pilot))
        record[k]=line
    summaries=sum(counts.values(),Counter())
    require(summaries['missing']+summaries['winners']==960 and
        summaries['pilot_approved']+summaries['pilot_missing']+summaries['pilot_withheld']==240,'partitions')
    info=['# H-12 · Поддержка пилотных карт S38','',
       'Учебные ID записаны до обучения S38. Для каждой карты учитывается свой победивший маршрут. Неподтверждённая геометрия исключает расчёт узкого коридора. Это не свидетельство пересечения с другой выборкой.','',
       '| Семейство | Есть путь | Подтверждён коридор | Отложено | В пилоте без пути | В пилоте без подтверждения | В пилоте допущено |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for group,stat in [*sorted(counts.items()),('Всего',summaries)]:
        info.append('| '+group+' | '+' | '.join(str(stat[k])for k in ('winners','approved','withheld','pilot_missing','pilot_withheld','pilot_approved'))+' |')
    for s,title in [('absent','Нет победившей поездки'),('withheld','Для нового коридора нет подтверждения'),('approved','Коридор подтверждён')]:
        ids=sorted((z['name'],k)for k,z in record.items()if z['pilot'] and z['state']==s)
        info.extend(['','## '+title+' · '+str(len(ids)),'','| Учебная карта | ID задания |','|---|---|'])
        info.extend('| '+n+' | '+chr(96)+k+chr(96)+' |'for n,k in ids)
    evidence=save(BASE/'pilot.md',('\n'.join(info)+'\n').encode())
    cfg=dict(inputs={name(p):digest(p) for p in files},groups=counts,total=summaries,listing=evidence,panel=save(BASE/'panel.json',record))
    print(name(BASE),save(BASE/'registered.json',cfg),summaries)
def validate(mode):
    p=BASE/'registered.json';r=coverage.signed(BASE,'registered.json')
    require(digest(BASE/'panel.json')==r['panel']and digest(BASE/'pilot.md')==r['listing'],'index')
    details=read(BASE/'panel.json');q=c.OUT/mode
    doc=read(q/'verified.json')
    require(doc['code']==digest(Path(c.__file__))and doc['detail']==digest(q/'cases.json'),'independent checks')
    review=read(q/'cases.json')
    require(review.keys()=={t for t,v in details.items()if v['state']!='absent'},'complete winners')
    info=defaultdict(Counter);lines={};pilots={'absent':[],'withheld':[]}
    for t,v in details.items():
        cat=v['state']
        if v['pilot']and cat in pilots:pilots[cat].append(t)
        if cat=='absent':continue
        point=review[t];act=point['action']
        require(v['shape']==point['shape']and v['pilot']==point['pilot']and v['family']==point['family']
              and (cat=='approved')==point['approved'],'different classification')
        if cat=='withheld'and mode=='live':require(act=='withheld','inadmissible')
        if act not in ('helpful','protective'):continue
        for group in [v['family'],'sum','direct' if cat=='withheld' else 'certified','resource:'+v['category']]:
            info[group].update(helpful=int(act=='helpful'),protective=int(act=='protective'),outside=int(act=='helpful'and not v['pilot']))
        lines[t]=dict(stage=mode,mode=('native'if cat=='withheld'else'corridor'),action=act,name=v['name'])
    sums=info['sum'];g=doc['counts']
    require(sorted(pilots['absent'])==doc['pilot_without_witness']and sorted(pilots['withheld'])==doc['pilot_without_certificate'],'pilot')
    fam=sorted(k for k in r['groups']if info[k]['helpful'])
    require(all(g[k]==sums[k] for k in ('helpful','protective','outside'))and fam==doc['helpful_families'],'counts')
    passed=sums['helpful']>=45 and sums['outside']>=15 and sums['protective']>=8 and len(fam)>=6
    require(passed==doc['gate'],'wrong gate')
    record=dict(prior=digest(p),validated=digest(q/'verified.json'),groups=info,training=lines,gate=passed,families=fam)
    print(name(BASE),save(BASE/(mode+'.json'),record),mode,passed,dict(sums),fam)
if __name__=='__main__':
    v=sys.argv[1]
    require(v in ('prepare','live','direct'),'mode')
    prepare()if v=='prepare'else validate(v)
