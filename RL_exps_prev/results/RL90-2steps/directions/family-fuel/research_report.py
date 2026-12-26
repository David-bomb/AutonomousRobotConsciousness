"""Summarize map-paired physical outcomes, matched direction estimates and experiment boundaries."""
import json,math
from banks import HERE,save,digest
def read(n):return json.loads((HERE/n).read_bytes())
def test(w,l):
    n=w+l
    if n==0:return 1.
    return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
def counts(z):return dict(success=z['success'],rescued=len(z['rescued']),lost=len(z['lost']),net=z['net'],changed=len(z['changed']),overrides=z['overrides'])
def main():
    f=read('freeze.json');fit=read('fit.json');v=read('development-choice.json');s=f['preset'];prefix='hard-' if f['variant']=='hard' else '';dr=read(prefix+'direction-results.json')['sets'];a={};tier={};bank_dif={}
    for b in ('pick','first','second'):
        arms=read(b+'-summary.json')['arms'];a[b]={};tier[b]={}
        for n,k in [('wave9','parent'),('ordinary','ordinary-'+s),('family','family-'+s)]:a[b][n]=counts(arms[k]);tier[b][n]=arms[k]['tiers']
        from banks import lines
        rows=lines(HERE/('pick-routes.jsonl' if b=='pick' else 'held-'+b+'.jsonl'));same=0;w=[];l=[]
        for r in rows:
            ordinary=r['trips']['ordinary-'+s];family=r['trips']['family-'+s];same+=ordinary['actions']==family['actions'];ok=family['outcome']=='SUCCESS';base=ordinary['outcome']=='SUCCESS'
            if ok and not base:w.append(r['index'])
            if base and not ok:l.append(r['index'])
        bank_dif[b]=dict(family_exclusive=w,ordinary_exclusive=l,identical_action_paths=same,paired_exact=test(len(w),len(l)))
    combined={n:{k:sum(a[b][n][k] for b in ('first','second')) for k in ('success','rescued','lost','net','changed','overrides')} for n in ('wave9','ordinary','family')}
    for z in combined.values():z['paired_exact']=test(z['rescued'],z['lost'])
    crit=read('critical-results.json')['sets'];src=read('source-starts-summary.json')['arms'];paths={g:{n:counts(x[n]) for n in ('parent','ordinary','family')} for g,x in crit.items()};secondary={n:counts(src[n]['all']) for n in ('parent','ordinary','family')};goal={n:all(a[b][n]['success']>=90 for b in ('first','second')) for n in combined};transfer={n:combined[n]['net']>0 and all(a[b][n]['net']>=0 for b in ('first','second')) for n in ('ordinary','family')}
    save(HERE/'results.json',dict(variant=v,preset=s,banks=a,tier_counts=tier,combined_held=combined,direct_pair_estimates=bank_dif,secondary400=secondary,critical=paths,direction_keys={k:dr[k] for k in ('fresh-pick/all','fresh-pick/critical','fresh-pick/critical-H4','fresh-pick/early-eight','w9-validation/critical-H4','w9-validation/last-viable')},reached_90_on_both=goal,registered_positive_transfer=transfer,freeze=digest(HERE/'freeze.json'),smoke=read('smoke-first.json')))
    prose=['# Четыре семейства и направление к ближайшей F','',f'На двух заранее отложенных сотнях wave9 завершила {combined["wave9"]["success"]}/200 поездок, обычная смесь — {combined["ordinary"]["success"]}/200, смесь с семейной разметкой — {combined["family"]["success"]}/200.','', '| Набор | wave9 | Обычная смесь | Семейная смесь |','|---|---:|---:|---:|']
    def display(z):return f'{z["success"]} (+{z["rescued"]}/−{z["lost"]})'
    for b,title in [('pick','Подбор, 100'),('first','Первая отложенная сотня'),('second','Вторая отложенная сотня')]:prose.append(f'| {title} | {a[b]["wave9"]["success"]} | {display(a[b]["ordinary"])} | {display(a[b]["family"])} |')
    prose.append(f'| Вторичная физическая проверка, 400 | {secondary["parent"]["success"]} | {display(secondary["ordinary"])} | {display(secondary["family"])} |');prose+=['','В скобках указаны спасённые отказы и утраченные финиши wave9. Вторичная серия состоит из 100 карт каждого уровня сложности из исходной учебной библиотеки. Все 400 карт исключены из обучения общей пространственной сети и обеих голов. Строгие выводы о двух зарегистрированных новых сотнях приведены отдельно.','',f'На 196 последних спасаемых ошибках wave9, взятых непосредственно перед необратимым ходом, обычная смесь довела до финиша {paths["last-viable"]["ordinary"]["success"]}, семейная смесь — {paths["last-viable"]["family"]["success"]}. На 196 сопоставимых успешных продолжениях осталось {paths["success-control"]["ordinary"]["success"]} и {paths["success-control"]["family"]["success"]} финишей. Эти состояния целенаправленно выбраны после изучения исхода wave9 и не представляют случайный старт.','',f'Головы обучены на {fit["train"]:,} состояниях {fit["train_geometries"]:,} геометрий; {fit["valid"]:,} состояний {fit["valid_geometries"]:,} других геометрий использованы для диагностики. Кроме общих наблюдений и физических датчиков контроллер получает только предыдущие значения F и R. Сохранённые действия можно воспроизвести по файлу `REPRODUCE.md`.','', '| Состояния | Число | Общая основа | Обычная смесь | Семейная смесь | Угадано семейство |','|---|---:|---:|---:|---:|---:|']
    for k,title in [('fresh-pick/all','Новая подборочная сотня'),('fresh-pick/early-eight','Первые восемь шагов'),('fresh-pick/critical','Малый топливный запас'),('fresh-pick/critical-H4','Малый запас, H4'),('w9-validation/last-viable','Последние спасаемые состояния вне обучения голов'),('w9-validation/critical-H4','Критические H4 из маршрутов W9 вне обучения голов')]:
        z=dr[k];prose.append('| '+' | '.join(map(str,[title,z['n'],*z['top'],z['route']]))+' |')
    prose+=['','В таблице направлений каждый верный выбор уменьшает фактический F на один. Задача направления отличается от выбора жизнеспособного хода к финишу. Показания внутри одной геометрии зависимы. Доверительные интервалы в `direction-results.json` получены повторной выборкой целых геометрий. Часть исходных контрольных состояний wave9 находилась на геометриях предобучения общей основы. Свежая подборочная сотня и вторичная серия из 400 геометрий исключают это пересечение.','',f'Заморожена архитектура `{f["variant"]}`, общий допуск `{s}`. Заморозка SHA-256 `{digest(HERE/"freeze.json")}`. В `first-witnesses.json` и `second-witnesses.json` сохранены обычные снимки при первом расхождении, исходные запасы и изменение истинного F для обоих решений. Физические исходы всех политик и полные последовательности действий находятся в обоих `held-*.jsonl`.','',f'Полная проверка стандартного ABI воспроизвела 100 поездок обеих моделей. Действия семейной модели совпали на {read("smoke-first.json")["actions"]["family"]} шагах, обычной — на {read("smoke-first.json")["actions"]["ordinary"]}.']
    (HERE/'README.md').write_text('\n'.join(prose)+'\n',encoding='utf8');print('report',a,flush=True)
if __name__=='__main__':main()
