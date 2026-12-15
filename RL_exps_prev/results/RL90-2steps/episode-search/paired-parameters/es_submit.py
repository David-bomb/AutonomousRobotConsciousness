"""Assemble protocol records and immutable attachments within the submission size ceiling."""
from pathlib import Path
import json,shutil
from es_banks import HERE,DEST,put,sha
from es_analysis import obj
def main():
    both=obj('both-physical.json');held=[obj(s+'-physical.json') for s in ('hold-1','hold-2')];fit=obj('training-done.json');index=obj('artifact-index.json')['files'];rep=obj('official-repeat.json')['counts'];p=obj('pilot-result.json');sec=obj('multiple-decision-results.json')
    diff=both['pairs']['W9 -> primary'];v=both['pairs']['random -> primary'];effect=sec['pairs']['first-only -> full'];O=sec['outcomes']
    c=lambda b,n:b['arms'][n]['success']
    text=f"Парный поиск прошёл {c(held[0],'primary')}/100 и {c(held[1],'primary')}/100, W9 — {c(held[0],'W9')}/100 и {c(held[1],'W9')}/100, а равнобюджетный случайный поиск — {c(held[0],'random')}/100 и {c(held[1],'random')}/100. Новые финиши / потери основной версии к W9: {diff['gains']}/{diff['losses']}. Перепроверены все {rep['cold_native_steps']} действий четырёх политик на 200 картах."
    ids=['complete-episode-source','paired-terminal-search','first-vs-later-actions','stationary-held-comparison']
    rec=[dict(id=ids[0],kind='source',text='Штатные полные поездки на заранее зарегистрированных 192 учебных геометриях, отдельной сотне подбора и двух новых сотнях. Физика проверена отдельным вычислением шагов и ресурсов. Нулевая поправка побайтно повторяет W9.',refs=[],files=['registration.md','multiple-decisions.md','generation-proof.json','preflight.json','seal.json','artifact-index.json'],details=dict(source_type='physical terminal rewards and associated action traces',family='stationary paired parameters',locator=str(DEST/'training-and-pilot-trips.zip'),sha256=index['training-and-pilot-trips.zip']['sha256'])),
        dict(id=ids[1],kind='experiment',text=f"Выбран учебный радиус {p['radius']}. Парный ES и случайный поиск использовали по {fit['logical_rides_per_algorithm']} полных поездок каждый на одних картах. Обновления, пары знаков, средние параметры и равные бюджеты независимо перепроверены.",refs=[ids[0]],files=['pilot-result.json','training-done.json','optimizer-audit.json','training-repeat.json','freeze.json'],details=dict(state='executed',method='Два потока из шести противоположных по знаку направлений; терминальные разности в ES, лучшая случайная проба в сравнении.',reproduce='es_search.py learn; es_analysis.py optimizer; es_search.py pick',scope='192 registered spatial training maps, separate pick seed 893353103.')),
        dict(id=ids[2],kind='experiment',text=f"На 192 учебных картах только первая подмена достигла B {O['first-only'].get('SUCCESS',0)} раз, вся стационарная политика {O['full'].get('SUCCESS',0)} раз. Последующие изменения обеспечили {effect['gains']} дополнительных финишей и {effect['losses']} потерь.",refs=[ids[0],ids[1]],files=['multiple-decision-results.json'],details=dict(state='executed',method='Полный ES, первое отличие с дальнейшей W9, пропуск первого отличия с дальнейшим ES и нулевая W9.',reproduce='es_verify.py causal; es_analysis.py secondary',scope='192 учебные геометрии; диагностика после фиксации модели.')),
        dict(id=ids[3],kind='experiment',text=text+f" Парный результат относительно случайного поиска: +{v['gains']}/−{v['losses']}.",refs=[ids[0],ids[1]],files=['report.md','both-physical.json','hold-1-physical.json','hold-2-physical.json','official-repeat.json','primary-weights.json','random-weights.json'],details=dict(state='executed',method='Четыре стационарные политики на двух сотнях, с физическим входом в B и независимым пошаговым холодным повтором.',reproduce='es_search.py held; es_verify.py repeat; es_analysis.py held',scope='Семена 893353101/102, 25 карт H1–H4, отдельные от подбора и исторических контрольных.'))]
    rec[1]['files'].append('selection-audit.json');rec[3]['files'].append('held-first-differences.json')
    names={n for r in rec for n in r['files']};encoded=lambda n:((HERE/n).stat().st_size+2)//3*4
    assert all((HERE/n).stat().st_size<=2000000 for n in names);size=sum(encoded(n) for n in names);assert size<=8000000
    for i,n in [(0,'geometry-banks.zip'),(3,'hold-1-trips.zip'),(3,'hold-2-trips.zip'),(0,'training-and-pilot-trips.zip'),(1,'pick-trips.zip'),(2,'train-intervention-and-repeat.zip')]:
        if (HERE/n).stat().st_size<=2000000 and size+encoded(n)<=8000000:
            rec[i]['files'].append(n);names.add(n);size+=encoded(n)
    put(HERE/'submission.json',dict(summary=text,records=rec,next=['Решение о центральном контроле принимает директор согласно зарегистрированному порогу двух новых сотен.']))
    out=HERE.parent/'work/paired-parameters/attempt-1';out.mkdir(parents=True,exist_ok=True)
    for n in sorted(names|{'submission.json'}):
        if not (out/n).exists():shutil.copyfile(HERE/n,out/n)
        assert sha(HERE/n)==sha(out/n)
    print('assembled',len(names),'attachments',size,'encoded bytes',flush=True)
if __name__=='__main__':main()
