"""Create the human report, registered source and executed experiment for the lab."""
import shutil
from analysis_support import HERE,read,checksum
from runtime import ROOT,save
def main():
    work=HERE.parent/'work/fuelreturn/attempt-1';bundle=HERE/'export'
    name='fuelreturn-source-v1';score=read('scores.json')['scores']
    pairs=[(k,score[k]['control']['metrics']['success'],score[k]['full']['metrics']['success']) for k in ('fit','pick','A','B','dev')]
    sentence=', '.join(f'{key} {a}→{b}' for key,a,b in pairs)
    source=['catalog.json','freeze.json','report.md','scores.json']
    exp=['fuel_policy.py','runtime.py','survival.py','step_controller.py','weights.json','fuelreturn.dll','survival.dll','witness.dll',
        'reported-A.jsonl','reported-B.jsonl','reported-dev.jsonl','selection-pick-weights.json','pick-configs.json','physics-audit.json',
        'replay-A.json','replay-B.json','canonical-replay.json','reference-check.json','deployment-check.json']
    negative=['failures.json','F-without-R-train.json','control-fit-fatal.json','refuel-fit.jsonl']
    for f in source+exp+negative:
        origin=bundle/f if (bundle/f).exists() else HERE/f
        shutil.copy2(origin,work/f)
    summary='Заморожена поправка после первого сервиса. Число физических SUCCESS у контроля и полной политики соответственно составило '+sentence+'.'
    obj=dict(summary=summary,records=[
        dict(id=name,kind='source',text='Код, веса, исследованные альтернативы, учебные банки, физические действия и хеши проверки сохранены в каталоге Diplom.',
            refs=['rl90-departure-bundle'],files=source,details=dict(locator=str(ROOT/'results/RL90-2steps/fuelreturn/catalog.json'),family='rl90-fuel-return',source_type='local primary artifacts',
                freeze=checksum(bundle/'freeze.json'))),
        dict(id='fuelreturn-paired-v1',kind='experiment',refs=[name],files=exp,text=summary,details=dict(state='executed',
            method='Старт в A, P=2, единичный детерминированный эпизод на геометрию. Сравнение с path-head 13 плюс release_phase. Параметры выбраны по train 200+100 и заморожены до A/B и dev. Выполнены независимый повтор каждого хода и отдельная проверка физики.',
            reproduce='Из Diplom: venv/Scripts/python.exe -B results/RL90-2steps/fuelreturn/reproduce.py dev --workers 2. Другой интерфейс проверяется параметром --single.',
            scope='fit200, train-pick100, две отдельные сотни общего учебного резерва и dev100. I–III закрыты.',paired={k:score[k]['full']['paired'] for k,_,_ in pairs})),
        dict(id='fuelreturn-failures-v1',kind='failure',refs=['fuelreturn-paired-v1'],files=negative,
            text='Преждевременный возврат по одному запасу ухудшал результат. На 35 полных общих картах 15 вариантов имели 2–10 потерянных финишей и ноль спасённых. Учитель отдельно локализовал 47 контрольных терминальных ошибок на fit.',
            details=dict(scope='Сетку возврата остановили на 35 картах. Отказы, частичные группы поздних голов и полные неудачные заезды сохранены.'))],
        next=['Куратору проверить регистрацию и парные исходы. Композиция с иной ранней сетью требует нового физического сравнения.'])
    save(work/'submission.json',obj)
if __name__=='__main__':main()
