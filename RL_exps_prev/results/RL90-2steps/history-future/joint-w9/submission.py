"""Prepare the formal, evidence-bearing orchestrator record after verified external publication."""
import json,shutil
from banks import P,write
WORK=P.parent/'work/joint-w9/attempt-1'
def read(n):return json.loads((P/n).read_bytes())
def main():
    exp=read('export-check.json');smoke=read('published-smoke.json');assert smoke['passed'] and smoke['manifest']==exp['manifest']
    res=read('results.json');hist=read('historical-results.json')['all'];new=read('new-results.json')['all'];fresh=res['physical'].get('fresh')
    if fresh:
        c=fresh['vs']['wave9'];msg=f"Совместная модель на двух новых сотнях завершила {fresh['counts']['joint-H24']}/200, W9 {fresh['counts']['wave9']}/200; {len(c['gains'])} спасений и {len(c['losses'])} потерь. Допуск к передаче {'выполнен' if res['promotion'] else 'не выполнен'}."
    else:msg=f"Учебный допуск к свежим полным стартам остался закрыт. Зафиксированные основания: {res['physical_gate']}."
    source=['delivery.json','export-check.json','published-smoke.json','seal.json','freeze.json','README.md','REPRODUCE.md']
    study=['protocol.json','banks.json','historical-results.json','supplement-results.json','new-results.json','physical-gate.json','counterexamples.json','rank-uncertainty.json','mechanism.json']
    checks=['verify-historical.json','verify-supplement.json','verify-new-scores.json','verify-new-real.json','verify-legacy-real.json','inclusive-cost.json','tail-lattice-audit.json',
            *('runtime-'+m+'.json' for m in ('wave9','old','strict-H1','joint-H24','raw-H24'))]
    phys=['results.json',*([b+'-results.json' for b in ('pick','first','second')] if fresh else [])]
    WORK.mkdir(parents=True,exist_ok=True)
    for f in set(source+study+checks+phys):shutil.copy2(P/f,WORK/f)
    def experiment(key,text,files,scope,method):
        return dict(id=key,kind='experiment',text=text,refs=['joint-w9-source'],files=files,details=dict(state='executed',family='joint-w9',method=method,scope=scope,reproduce='REPRODUCE.md'))
    h=hist['modes']['joint-H24']['maps'];n=new['modes']['joint-H24']['maps']
    result=dict(summary=msg,records=[
        dict(id='joint-w9-source',kind='source',text='Замороженный публикуемый вход W9, исходные карты и команды, пары реальных исходов, полные гипотезы, свидетельства и проверки SHA-256.',refs=[],files=source,
             details=dict(locator=exp['destination']+'/delivery.json',sha256=exp['manifest'],source_type='reconstructed-history-physical-futures',family='joint-w9')),
        experiment('joint-w9-causal',f"В прежней серии строгий H24 спас {h['gains']} и потерял {h['losses']} по геометриям. На 2000 новых учебных геометрий он спас {n['gains']} и потерял {n['losses']}.",study,
            '129 прежних вмешательств на 115 геометриях, шесть дополнительных и новая сбалансированная серия из 2000 исходных геометрий.','Одинаковые два реальных действия, карта и фаза на каждом гипотетическом продолжении. Истинная W9 и два горизонта, независимое сравнение с допущением обеих фаз и с H24 без отбора прошлого.'),
        experiment('joint-w9-verification','Физика, терминальные исходы, диагностические горизонты и внутренняя совместимость восстановленных префиксов проверены отдельным проигрыванием.',checks,
            'Вся причинная серия. Время по 20 детерминированно выбранным прежним вмешательствам в независимом процессе на каждый метод.','Независимая решётка, расстояния, память, запасы и фаза; повторная сборка обоих фактических маршрутов из A.'),
        experiment('joint-w9-natural',msg,phys,'Зарегистрированные семена 893350101/102 и 103 для подбора.','Отдельная загрузка замороженной политики на каждый метод и каждую карту. Попарная проверка команд и терминальных исходов в штатной среде.')],next=[])
    write(WORK/'submission.json',result);print(msg)
if __name__=='__main__':main()
