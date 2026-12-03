import shutil
from base import *
WORK=P.parent/'work/last-frontier/attempt-1'
def main():
    exp=read(P/'export-check.json');sm=read(P/'published-smoke.json');assert sm['manifest']==exp['manifest'] and sm['passed']
    natural=read(P/'natural-summary.json');assert not natural['physical_training_trigger']
    source=['delivery.json','export-check.json','published-smoke.json','seal.json','README.md','MATH.md','REPRODUCE.md','source-record.json']
    truth=['plan.json','witness-proof.json','canonical-proof.json','witness-summary.json','independent-check.json']
    data=['natural-summary.json','direction-audit.json','counterexamples.json','ordinary-entry-check.json','banks.json'];WORK.mkdir(exist_ok=True,parents=True)
    for f in source+truth+data:shutil.copy2(P/f,WORK/f)
    text='Дополнительный предел длины сузил множество последних переходов у 5/51 поздних отказов W9 и 0/102 успехов. Порог шесть не достигнут. Независимые физические и явные поиски сохранили все проверенные истинные дуги.'
    def experiment(name,summary,files,scope,method):
        return dict(id=name,kind='experiment',text=summary,refs=['last-frontier-source'],files=files,
            details=dict(state='executed',family='last-frontier',method=method,scope=scope,reproduce='REPRODUCE.md, исходный код и сырые данные в delivery.json.'))
    records=[dict(id='last-frontier-source',kind='source',text='Замороженный публичный диагностический вход, 1600 учебных карт, 153 настоящие W9-ленты, доказательные свидетельства и покадровые измерения.',refs=[],files=source,
                  details=dict(locator=exp['destination']+'/delivery.json',sha256=exp['manifest'],family='last-frontier',source_type='geometry-certificate-physical-trajectories')),
             experiment('last-frontier-math','Проверены 1619 физических гарантийных маршрутов, включая 2429 диагоналей; все истинные последние дуги допустимых кратчайших продолжений на контрольных кадрах сохранены.',truth,
                        '1600 ранее выделенных учебных геометрий и независимый явный поиск на широких кадрах и трёх диагональных и геометрических примерах.',
                        'Восстановление исходных порядков генератора, каноническая физика против независимой, затем замкнутый перебор состояний до и после последнего ребра.'),
             experiment('last-frontier-signal',text,data,'51 поздний отказ, 102 сопоставимых успеха, вся фактическая лента после второй станции. Новые геометрические банки зарегистрированы заранее.',
                        'Одинаковые возможные пары i,j, внешний путь до B вне K; сравнение с отсечкой длины и без неё, проверка маршрута туда и обратно и штатного действия.')]
    write(WORK/'submission.json',dict(summary=text,records=records,next=[]));print(text)
if __name__=='__main__':main()
