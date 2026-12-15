import json,shutil
from hard_banks import HERE,RUN,sha,put
def read(n):return json.loads((HERE/n).read_bytes())
def main():
    fr=read('freeze.json');idx=read('artifact-index.json')['files'];fit=read('fit.json');pre=fr['primary'];blocks=[read(s+'-physical.json') for s in ('hold-1','hold-2')]
    w=lambda b,a:b['arms'][a]['outcomes'].get('SUCCESS',0)
    info=read('both-physical.json');a=info['paired']['W9 -> '+pre];u=info['paired']['uniform -> '+pre]
    text=f'Замороженный {pre}: {w(blocks[0],pre)}/100 и {w(blocks[1],pre)}/100; W9: {w(blocks[0],"W9")} и {w(blocks[1],"W9")}; uniform: {w(blocks[0],"uniform")} и {w(blocks[1],"uniform")}. Изменение к W9 +{len(a["gain"])}/−{len(a["loss"])}, к uniform +{len(u["gain"])}/−{len(u["loss"])}. Два официальных контроллера повторены на каждой из 200 карт.'
    src='true-terminal-branches';mod='paired-curriculum';res='terminals-transfer';dest=RUN/'curriculum/hard-terminal'
    records=[dict(id=src,kind='source',text=f'Истинный B или смерть/лимит для всех допустимых первых действий на {fit["fit"]["forks"]} учебных и {fit["validation"]["forks"]} внутренних развилках с последующим штатным исполнением.',
        refs=[],files=['artifact-index.json','pilot.json','terminal-opportunities.json','banks.json','seed-amendment.json','scale-amendment.json','physical-budget.json','cohort-amendment-20261128T104608Z.json','physical-budget-v2.json','seed-replay.json','lineage.json'],
        details=dict(source_type='genuine full sibling trajectories',family='terminal reward after stock continuation',locator=str(dest/'all-terminal-branches.zip'),sha256=idx['all-terminal-branches.zip']['sha256'])),
        dict(id=mod,kind='experiment',text='Пары моделей двух seed с единым числом обновлений сравнили равномерное распределение, увеличенную долю H4 и изменение порядка ровно тех же отобранных примеров.',
        refs=[src],files=['plan.json','selection-lock.json','selection-lock-v2.json','freeze.json','seal.json','implementation.zip','validation-one-change.json','fairness-and-refit.json'],
        details=dict(state='executed',method='Три ансамбля по два seed, общий набор независимых тренировочных и внутренних геометрий.',reproduce='hard_fit.py, hard_trials.py, hard_validation.py',scope='Отдельный fit, внутренняя валидация, подбор; оценки на hold были закрыты до заморозки.')),
        dict(id=res,kind='experiment',text=text,refs=[src,mod],files=['report.md','both-physical.json','hold-1-physical.json','hold-2-physical.json','counterexamples.json','official-replay.json','hold-1-trips.zip','hold-2-trips.zip'],
        details=dict(state='executed',method='Полные независимые физические поездки от A, парность по геометрии, независимый повтор установленного контроллера и вторичный расчёт каждого сохранённого хода.',reproduce='hard_trials.py hold-1 / hold-2, hard_verify.py, hard_results.py',scope='Две ранее невиденные сбалансированные сотни 893341101/102.'))]
    required={n for r in records for n in r['files']};size=lambda n:((HERE/n).stat().st_size+2)//3*4
    assert all((HERE/n).stat().st_size<=2000000 for n in required)
    total=sum(size(n) for n in required);assert total<=8000000,total
    for n in ['geometry-banks.zip','training-orders.zip','fit.json','pick-trips.zip','independent-branches-fit.json','independent-branches-student.json','independent-branches-extension.json','independent-branches-val.json']:
        if (HERE/n).stat().st_size<=2000000 and total+size(n)<=8000000:
            records[0 if n.startswith(('geometry','independent')) else 1]['files'].append(n);total+=size(n);required.add(n)
    put(HERE/'submission.json',dict(summary=text,records=records,next=['Сохранить текущую заморозку. Решение о переносе на следующие слепые серии согласовать с директором по заранее зафиксированному правилу.']))
    out=HERE.parent/'work/hard-terminal/attempt-1';out.mkdir(parents=True,exist_ok=True)
    for n in required|{'submission.json'}:
        f=out/n
        if not f.exists():shutil.copyfile(HERE/n,f)
        assert sha(HERE/n)==sha(f)
    print(text,total,flush=True)
if __name__=='__main__':main()
