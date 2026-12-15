from pathlib import Path
import json,shutil
from rev_banks import HERE,DEST,sha,put
def obj(n):return json.loads((HERE/n).read_bytes())
def main():
    f=obj('fit.json');bank=obj('both-physical.json');blocks=[obj(s+'-physical.json') for s in ('hold-1','hold-2')];idx=obj('artifact-index.json')['files']
    wins=lambda d,a:d['arms'][a]['outcomes'].get('SUCCESS',0);pair=bank['pairs']['W9 -> primary'];kind='обученный' if f['qualified'] else 'заранее заданный осторожный'
    text=f'Совместный разворот спас {f["actual"]["rescued_maps"]} различных fit-карт. Основной {kind} вариант достиг B {wins(blocks[0],"primary")}/100 и {wins(blocks[1],"primary")}/100, W9 — {wins(blocks[0],"W9")}/100 и {wins(blocks[1],"W9")}/100. Парный счёт к W9 +{len(pair["gain"])}/−{len(pair["loss"])}. Все шесть режимов повторены с начала эпизода.'
    src='observed-inverse-pairs';train='return-choice-gate';test='fixed-reverse-transfer'
    rec=[dict(id=src,kind='source',text='Физические пары одного обратного действия и штатного выбора на 3200 учебных и 800 внутренних геометриях. Обе ветви прослежены до B, гибели или лимита.',refs=[],
        files=['artifact-index.json','registration.json','bank-registration.json','generation-proof.json','guard-physics.json','fit-only-gate.json','fit-sources.json','val-sources.json','independent-physics-fit.json','independent-physics-val.json','structural-training.json','structural-independent.json'],
        details=dict(source_type='complete physical interventions',family='joint or fuel-only real sensor growth',locator=str(DEST/'all-physical-training-pairs.zip'),sha256=idx['all-physical-training-pairs.zip']['sha256'])),
        dict(id=train,kind='experiment',text=f'Порог обучения и отбор уникальных точек зарегистрированы до исходов; проверены фактическое предыдущее движение, его обратимость и совпадение обоих датчиков.',refs=[src],
        files=['fit.json','weights.json','seal.json','freeze.json','selection-lock.json','threshold-reproduction.json','implementation.zip','reproduce.json'],
        details=dict(state='executed',method='Два показания из реального предыдущего наблюдения, коды обратного и штатного ходов, истинная награда B. Раздельная проверка роста F без совместного роста R.',reproduce='rev_data.py, rev_fit.py, rev_threshold_check.py, rev_trials.py',scope='Только исходные train, внутренняя валидация и отдельная сотня подбора.')),
        dict(id=test,kind='experiment',text=text,refs=[src,train],files=['report.md','both-physical.json','hold-1-physical.json','hold-2-physical.json','official-held.json','held-counterexamples.json'],
        details=dict(state='executed',method='Шесть полных политик на двух свежих уравновешенных сотнях, независимый повтор каждого действия и отдельная перепроверка смен направления.',reproduce='rev_trials.py hold-1/hold-2, rev_verify.py hold-1/hold-2, rev_results.py held',scope='Seed 893349101/102, по 25 H1–H4 на сотню.'))]
    names={n for r in rec for n in r['files']};encoded=lambda n:((HERE/n).stat().st_size+2)//3*4
    assert all((HERE/n).stat().st_size<=2000000 for n in names);size=sum(encoded(n) for n in names);assert size<=8000000
    optional=[(test,'hold-1-complete-trips.zip'),(test,'hold-2-complete-trips.zip'),(src,'geometry-banks.zip'),(src,'fit-reserve-strata.json'),(src,'val-reserve-strata.json'),(src,'official-training-fit.json'),(src,'official-training-val.json'),(train,'pick-complete-trips.zip')]
    targets={r['id']:r for r in rec}
    for target,n in optional:
        if (HERE/n).stat().st_size<=2000000 and size+encoded(n)<=8000000:
            names.add(n);targets[target]['files'].append(n);size+=encoded(n)
    put(HERE/'submission.json',dict(summary=text,records=rec,next=['Передачу на независимые контрольные банки решает директор по зарегистрированному критерию +4 без снижения на отдельной сотне.']))
    out=HERE.parent/'work/reverse-choice/attempt-1';out.mkdir(parents=True,exist_ok=True)
    for n in names|{'submission.json'}:
        if not (out/n).exists():shutil.copyfile(HERE/n,out/n)
        assert sha(out/n)==sha(HERE/n)
    print('assembled',len(names),'encoded bytes',size,flush=True)
if __name__=='__main__':main()
