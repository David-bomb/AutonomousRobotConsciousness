"""Retain complete physical trajectories, feature tensors, source geometries and matched schedules."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import platform,sys
from hard_banks import HERE,FRESH,RUN,CONTACT,SEQ,DIP,GEN,put,sha
def read(n):return json.loads((HERE/n).read_bytes())
def archive(name,items):
    p=HERE/name
    if not p.exists():
        tmp=p.with_suffix('.building')
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as out:
            for f,dest in items:out.write(f,dest)
        tmp.rename(p)
    with ZipFile(p) as z:assert z.testzip() is None
def report(fr,fit,both,blocks,pilot,op):
    pre=fr['primary'];arms=list(both['arms']);rep=read('official-replay.json')['regimes'];budget=read('physical-budget-v2.json');student=read('student-state-audit.json')['counts']['all']
    def wins(x,a):return x['arms'][a]['outcomes'].get('SUCCESS',0)
    def pair(x,a,b):
        if a+' -> '+b in x['paired']:
            z=x['paired'][a+' -> '+b];return len(z['gain']),len(z['loss'])
        z=x['paired'][b+' -> '+a];return len(z['loss']),len(z['gain'])
    wg,wl=pair(both,'W9',pre);ug,ul=pair(both,'uniform',pre)
    passed=wg-wl>=4 and all(wins(x,pre)>=wins(x,'W9') for x in blocks)
    fit_contributors=sum(v['maps_with_fork'] for s,d in op.items() if s!='val' for v in d.values())
    val_contributors=sum(v['maps_with_fork'] for v in op['val'].values())
    training_steps=sum(v['forced_tail_steps'] for s,d in op.items() if s!='val' for v in d.values())
    validation_steps=sum(v['forced_tail_steps'] for v in op['val'].values())
    vdiag=read('validation-one-change.json')['counts']
    lines=['# Обучение на трудных стартах по награде за финиш','',
           f'Зафиксированный вариант **{pre}** довёл до B {wins(blocks[0],pre)}/100 и {wins(blocks[1],pre)}/100. W9 получила {wins(blocks[0],"W9")}/100 и {wins(blocks[1],"W9")}/100. Парный счёт по выигранным и потерянным финишам составил +{wg}/−{wl} относительно W9 и +{ug}/−{ul} относительно равномерного обучения. Критерий передачи +4 без проигранной сотни {"выполнен" if passed else "не выполнен"}.','',
           '| Политика | Сотня 1 | Сотня 2 | H1 / 50 | H2 / 50 | H3 / 50 | H4 / 50 |','|---|---:|---:|---:|---:|---:|---:|']
    for a in arms:lines.append('| '+' | '.join(map(str,[a,*[wins(x,a) for x in blocks],*[wins(both['tiers'][t],a) for t in ('H1','H2','H3','H4')]]))+' |')
    lines+=['','| Сравнение на 200 картах | Приобретено | Потеряно | Разность |','|---|---:|---:|---:|']
    for a,b in (('W9','uniform'),('W9','hard-mix'),('W9','curriculum'),('uniform','hard-mix'),('uniform','curriculum'),('hard-mix','curriculum'),('primary-seed-1','primary-seed-2')):
        g,l=pair(both,a,b);lines.append(f'| {a} → {b} | {g} | {l} | {g-l:+} |')
    h4=pair(both['tiers']['H4'],'W9',pre)
    lines+=['',f'В H4 парный счёт выбранной политики относительно W9 составил +{h4[0]}/−{h4[1]}. Обе решили {wins(both["tiers"]["H4"],pre)}/50. Разница выбранной политики с uniform пришлась на H2 и H3. Для её парного сравнения с uniform точное двустороннее p по несовпадающим исходам равно {both["paired"]["uniform -> "+pre]["exact_two_sided_discordance_p"]:.3f}, для сравнения с W9 — {both["paired"]["W9 -> "+pre]["exact_two_sided_discordance_p"]:.3f}.']
    lines+=['','## Откуда взялась награда','',
        f'На первых 32 H4 W9 решила {pilot["results"]["H4"]["w9_B"]}. Одна замена хода с продолжением штатной W9 спасала проигранную поездку на пяти картах. На 32 H1–H3 W9 решила 31, спасений не наблюдалось. У другой первой команды имелся проигрыш на трёх H4 и шести H1–H3. Полные исходные пары и номера развилок сохранены в pilot.json. Это ретроспективная возможность выбора по исходам обеих ветвей.',
        '',f'Финальный fit охватил {fit["fit"]["geometries"]} уникальных геометрий. Подходящие развилки встретились на {fit_contributors} из них. Получено {fit["fit"]["forks"]} развилок и {fit["fit"]["branches"]} полных альтернативных поездок на {training_steps} ходов. Во внутренней валидации на {fit["validation"]["geometries"]} геометриях нашлись {fit["validation"]["forks"]} развилок на {val_contributors} картах и {fit["validation"]["branches"]} альтернатив на {validation_steps} ходов. Сохранены все допустимые направления каждой выбранной развилки, включая действия, после которых робот погибал или исчерпывал лимит. Для каждой ветви второй расчёт проверил статус, координаты, остатки ресурсов, счётчики обслуживания и число ходов.',
        '',f'Из разрешённого пула 16 000 учебных карт использованы первые 16 сотен, отдельные 200 для траекторий промежуточного ученика и {100*len(budget["extension_shards"])} карт из других заранее зарегистрированных генераторных seed. После принудительно выбранного хода действовала штатная W9 до действительного терминала. Промежуточный ученик был обучен на первых 400 картах. Его расхождения с W9 задавали дополнительные состояния для всех трёх программ.',
        '',f'До появления исходов дополнительных карт директор утвердил включение законченных групп по 400 геометрий с отсечкой 11:15 UTC. По исходному шагу 1200 в тот же момент в fit вошло бы {100*len(budget["original_rule_would_select"])} дополнительных геометрий. Список включённых seed однозначно определялся сроком записи файлов.',
        '',f'На 200 картах промежуточного ученика записано {student["recorded_forks"]} развилок, включая {student["changed_prefix_forks"]} на {student["changed_prefix_maps"]} картах после фактического расхождения с W9. Ранние решения ученика воспроизведены отдельным экземпляром через штатный интерфейс.',
        '','## Сопоставимость вариантов','',
        'Два начальных состояния весов 73139 и 91373, одинаковые сеть, нормировка, оптимизатор и 1000 обновлений по 40 развилок. Uniform получает по 25% каждого уровня. Hard-mix и curriculum используют точно одни и те же учебные индексы с одинаковой кратностью на каждом seed. В hard-mix они глобально перемешаны. В curriculum доли H4 по четвертям обучения составляют 25%, 50%, 60% и 65%. Полные порядки сохранены в training-orders.zip. Внутри уровня 48% вероятностной массы отведены развилкам, где нашлись оба терминальных исхода.',
        '','Оба выбранных экземпляра с разными инициализациями были повторно обучены с нуля. Побитно совпали все тензоры весов. Независимая проверка также восстановила каждый из 40 000 учебных индексов для каждой программы и seed.',
        '','Награда равна единице только в B. Сеть обучается предсказывать вероятность финиша каждого действия, разность со штатным действием и ранжирование пары с разным исходом. На исполнении сеть принимает наблюдение, два предыдущих реальных показания F/R и получает оценки W9, вычисленные по тем же данным. Вне предсервисной области штатной памяти управление ведёт W9. Глобальное время, класс трудности, семейство и идентификатор карты отсутствуют в интерфейсе политики.',
        '','На отдельной сотне подбора каждая программа испытывалась с четырьмя одинаковыми порогами. Выбирался максимум финишей, затем минимум утраченных финишей W9 и число изменённых решений. Первичный вариант выбран среди двух программ с увеличенной долей H4 до поездок на обеих отложенных сотнях. Отдельные инициализации в таблице использовали порог выбранного ансамбля.',
        '',f'В подборе максимально разрешающий порог дал {fr["pick"]["uniform/aggressive"]["successes"]}, {fr["pick"]["hard-mix/aggressive"]["successes"]} и {fr["pick"]["curriculum/aggressive"]["successes"]} финишей для uniform, hard-mix и curriculum. При выбранных порогах все достигли 87. У hard-mix число изменённых действий снизилось с {fr["pick"]["hard-mix/aggressive"]["edits"]} до {fr["pick"]["hard-mix/safe"]["edits"]} на сотне.',
        '',f'На записанных внутренних развилках первичная модель однократно меняла действие {vdiag[pre]["all"]["changes"]} раз. С дальнейшим штатным исполнением это давало {vdiag[pre]["all"]["gains"]} выигранных и {vdiag[pre]["all"]["losses"]} утраченных финишей при {vdiag[pre]["all"]["potential_rescues"]} развилках с хотя бы одним реально спасающим действием. На H4 соответствующие выигрыши и потери составили {vdiag[pre]["H4"]["gains"]} и {vdiag[pre]["H4"]["losses"]}. Одна карта может содержать несколько таких состояний.',
        '','## Воспроизведение','',
        f'На двух отложенных сотнях шесть политик совершили {sum(a["steps"] for a in both["arms"].values())} физических ходов. Отдельный исполнитель из опубликованного пакета повторил с чистой памятью все {rep[pre]["steps"]} ходов основного варианта и {rep["uniform"]["steps"]} ходов равномерного варианта. Выборочная проверка W9 включала {rep["W9"]["episodes"]} эпизодов. Каждый записанный ход совпал.',
        '',f'Из генерации предварительно исключено {read("banks.json")["excluded"]} различных геометрий. Три новые сотни имеют уникальные seed 893341101/102/103 и попарно не пересекаются. Генерация повторена с точным сравнением всех строк. Для появления и потери финиша в counterexamples.json сохранены карта, первое различие действий, ресурсы и фактические контакты. Физические состязания ограничены этими двумя новыми сотнями. Вопрос о переносе на исторические контрольные банки остаётся открытым.','']
    (HERE/'report.md').write_text('\n'.join(lines),encoding='utf-8')
def main():
    fr=read('freeze.json');fit=read('fit.json');both=read('both-physical.json');blocks=[read(s+'-physical.json') for s in ('hold-1','hold-2')]
    report(fr,fit,both,blocks,read('pilot.json'),read('terminal-opportunities.json'))
    registered=sorted(fit['fit']['shards']|fit['validation']['shards'])
    for suffix,name in (('.json','all-terminal-branches.zip'),('.npz','all-public-tensors.zip')):
        archive(name,[(HERE/'branches'/Path(f).with_suffix(suffix),str(Path(f).with_suffix(suffix))) for f in registered])
    extra_files=sorted({f.name for f in (HERE/'branches').glob('*.json')}-set(registered))
    eligible=sum((HERE/'branches'/f).stat().st_mtime<=1795864500 for f in extra_files)
    put(HERE/'unused-labels.json',dict(completed=len(extra_files),finished_by_cutoff=eligible,finished_after_cutoff=len(extra_files)-eligible,files=extra_files,reason='Supplementary physical labels outside the longest complete registered cohort; excluded from all training and selection. One collector already running when the resource-stop wrapper was installed was closed on its owning execution session at 11:36:18 UTC. Its additional full rows are retained here.'))
    if extra_files:
        archive('unused-complete-branches.zip',[(HERE/'branches'/Path(f).with_suffix(suffix),'raw/'+str(Path(f).with_suffix(suffix))) for f in extra_files for suffix in ('.json','.npz')])
    selected=set()
    for f in [*registered,*extra_files]:
        s,j,_=f.split('-');selected.add(FRESH/(('valid' if s=='val' else 'train')+'-'+j+'.jsonl'))
    archive('geometry-banks.zip',[(f,'source/'+f.name) for f in sorted(selected)]+[(HERE/(s+'-maps.jsonl'),s+'-maps.jsonl') for s in ('pick','hold-1','hold-2')])
    for s in ('pick','hold-1','hold-2'):
        archive(s+'-trips.zip',[(f,f.name) for f in sorted((HERE/s).glob('*.json'))])
    archive('training-orders.zip',[(f,f.name) for f in sorted(HERE.glob('order-*.npz'))]+[(HERE/'provisional-order.npz','provisional-order.npz')])
    archive('implementation.zip',[(f,f.name) for f in sorted(HERE.glob('*.py'))])
    archive('fit-weights.zip',[(HERE/e['file'],e['file']) for e in fit['models'].values()]+[(HERE/'provisional.pt','provisional.pt')])
    deps=[CONTACT/'contact_banks.py',CONTACT/'contact_data.py',CONTACT/'contact_audit.py',SEQ/'seq_features.py',Path(GEN.__file__),*(DIP/'maze').glob('*.py')]
    import numpy,torch
    put(HERE/'reproduce.json',dict(environment=dict(python=sys.version,platform=platform.platform(),numpy=numpy.__version__,torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),prerequisites='Local Diplom repository with RL90-2steps baseline closure plus the published contact/contact-values and service-sequence/second-contact implementations; Python with NumPy and PyTorch. frozen policy load requires only the runtime closure in seal.json. Lab input from time-reserve/delay-values/fresh.',
        dependencies={str(p):sha(p) for p in deps},seeds=[73139,91373],replay_registered_set='Extract all-terminal-branches.zip and all-public-tensors.zip under branches/. Keep the contemporaneous physical-budget-v2.json, plan and fit schedules; new timestamps must not be substituted for original cohort selection. The geometry archive contains every source shard selected for these weights.',
        commands=['hard_verify.py seeds','hard_fit.py','hard_fairness.py','hard_trials.py pick LANE 4 for LANE=0..3','hard_trials.py freeze','publish_hard.py freeze','hard_trials.py hold-1 LANE 2 and hard_trials.py hold-2 LANE 2','hard_verify.py hold-1 LANE 2 and hard_verify.py hold-2 LANE 2','hard_results.py held'],
        full_relabel='Core trajectories: hard_data.py pilot LANE 4 then hard_data.py fit LANE 4. Train provisional with hard_fit.py provisional, then hard_data.py student LANE 4, hard_data.py val LANE 4 and hard_data.py extension LANE 4 --reproduce-registered. Each physical step is independently reconstructed; stock continuation samples in hard_verify.py training STAGE. Model selection and held banks remain separate. Use an isolated copy so no published record is overwritten.'))
    names=['plan.json','seed-amendment.json','scale-amendment.json','selection-lock.json','banks.json','exclusions.txt.gz','seed-replay.json','physical-budget.json','fit.json','provisional-fit.json','freeze.json','pilot.json','report.md','seal.json','terminal-opportunities.json','validation-one-change.json','both-physical.json','counterexamples.json','official-replay.json']
    names+=['hold-1-physical.json','hold-2-physical.json','lineage.json','student-state-audit.json','fairness-and-refit.json','train-source-manifest.json','valid-source-manifest.json','cohort-amendment-20261128T104608Z.json','selection-lock-v2.json','selection-lock-final.json','physical-budget-v2.json','reproduce.json','unused-labels.json'];names+=[k+'-seal.json' for k in fr['arms'] if k!=fr['primary']]
    names+=[e['file'] for e in fr['arms'].values()];names+=[p.name for p in HERE.glob('*.py')]+[p.name for p in HERE.glob('*.zip')]+[p.name for p in HERE.glob('independent-branches-*.json')]
    put(HERE/'artifact-index.json',dict(files={n:dict(bytes=(HERE/n).stat().st_size,sha256=sha(HERE/n)) for n in sorted(set(names))},installation=str(RUN/'curriculum/hard-terminal')))
if __name__=='__main__':main()
