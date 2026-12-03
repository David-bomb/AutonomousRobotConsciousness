import shutil
from common_run import *
WORK=P.parent/'work/raw-h24/attempt-1'
def main():
    gate=read(P/'primary-results.json');sm=read(P/'published-smoke.json');exp=read(P/'export-check.json');assert sm['passed'] and sm['manifest']==exp['manifest']
    z=gate['combined'];q=z['totals'];d=z['raw_vs_w9'];msg=f"Raw-H24 завершила {q['raw-H24']}/200, W9 {q['wave9']}/200. Спасено {len(d['gain'])}, потеряно {len(d['loss'])}, итог {d['net']:+d}. Первичный допуск {'выполнен' if gate['passed'] else 'не выполнен'}."
    source=['delivery.json','export-check.json','published-smoke.json','seal.json','README.md','REPRODUCE.md']
    test=['protocol.json','freeze.json','banks.json','concurrent-check.json','parity-gate.json','primary-results.json','physical-audit.json']
    if gate['passed']:test.append('confirmation-results.json')
    test2=['single-results.json','case-routes.json'];WORK.mkdir(exist_ok=True,parents=True)
    for n in set(source+test+test2):shutil.copy2(P/n,WORK/n)
    family='raw-h24-replication'
    def experiment(key,txt,files,scope,method):return dict(id=key,kind='experiment',text=txt,refs=['raw-h24-source'],files=files,details=dict(state='executed',family=family,scope=scope,method=method,reproduce='REPRODUCE.md'))
    one=read(P/'single-results.json')
    records=[dict(id='raw-h24-source',kind='source',text='Побайтовый перенос прежней диагностической политики, геометрические списки, полные движения и фактические ресурсы в двух рабочих копиях.',refs=[],files=source,
        details=dict(locator=exp['destination']+'/delivery.json',sha256=exp['manifest'],family=family,source_type='frozen-physical-replication')),
        experiment('raw-h24-primary',msg,test,'Две ранее не наблюдавшиеся сотни, по 25 карт четырёх уровней в каждой.','Новый экземпляр одного фиксированного входа для всех полных естественных стартов. Сравнение с W9 и старой joint-H24, отдельное воспроизведение физики.'),
        experiment('raw-h24-repeat',f"Однократная поправка завершила {one['once_success']}/200, полная {q['raw-H24']}/200. Разница из-за повторных действий {one['repeat_vs_once']['net']:+d}.",test2,'Те же 200 геометрий после завершения основного опыта.','Первое решение raw-H24, затем W9; сравнение с полными повторными вмешательствами.'),
        dict(id='raw-h24-transfer-hypothesis',kind='hypothesis',text='Многократные обычные поправки raw-H24 способны увеличить число финишей на независимых геометриях на заранее заданную величину.',refs=['raw-h24-source','raw-h24-primary','raw-h24-repeat'],files=['protocol.json'],
            details=dict(status='awaiting_verification' if gate['passed'] else 'needs_data',family=family,parents=[],assumptions=['Прежняя диагностическая прибавка отражает переносимое качество оценки будущей W9.'],
            scope='Штатные карты A→B при двухходовом расходе исправности и открытом обычном наблюдении.',predictions=['На двух первичных сотнях не менее четырёх дополнительных финишей по сумме и ни одной проигранной сотни.'],
            falsifiers=['Измерение ниже зарегистрированной границы прекращает подтверждение в этой серии.'],
            support=['raw-h24-primary'] if gate['passed'] else [],against=[] if gate['passed'] else ['raw-h24-primary'],alternatives=['Случайное завышение эффекта при сравнении нескольких прежних абляций.'],
            verification=[],uncertainty='Точные изменения исходов редки, перенос отдельных механизмов повторных решений остаётся неопределённым.',change='Первое заранее назначенное основное испытание этой побайтно прежней абляции.',next=[]))]
    write(WORK/'submission.json',dict(summary=msg,records=records,next=[]));print(msg)
if __name__=='__main__':main()
