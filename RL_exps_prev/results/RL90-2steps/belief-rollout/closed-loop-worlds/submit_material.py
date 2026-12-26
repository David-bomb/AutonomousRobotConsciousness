"""Prepare the orchestrator submission and its evidence-bearing attachments after publication."""
import json,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;WORK=P.parent/'work/closed-loop-worlds/attempt-1'
def read(s):return json.loads((P/s).read_bytes())
def main():
    r=read('results.json');exp=read('export-check.json');smoke=read('published-smoke-check.json');assert smoke['passed']
    msg=f'На удержанных 164 вмешательствах H24 спасла 8 и потеряла 3 против замороженной H1 без вмешательств; при равном пороге H1 спасла 7 и потеряла 3. В двух новых сотнях H24 спасла {r["fresh_gain"]}, потеряла {r["fresh_loss"]}, итог {r["fresh_net"]:+d}.'
    source=['delivery.json','export-check.json','published-smoke-check.json','README.md','REPRODUCE.md','seal.json']
    causal=['protocol.json','scale.json','native-parity.json','real-replay.json','predictions-audit.json','causal-assessment.json','matched-assessment.json','reconstructed-held-starts.json']
    phys=['cold-registration.json','prospective-freeze.json','equal-threshold-freeze.json','equal-cold-assessment.json','release-parity.json','cold-pick-results.json','cold-first-results.json','cold-second-results.json','results.json']
    terminal=[n for n in ['terminal-plan.json','terminal-scale.json','terminal-rule.json','terminal-assessment.json','terminal-audit.json','pilot-cycle-audit.json','terminal-cold-first-results.json','terminal-cold-second-results.json'] if (P/n).exists()]
    width=[n for n in ['world-count-plan.json','world-count-scheduling.json','world-count-assessment.json','world-count-audit.json','runtime-cost.json'] if (P/n).exists()]
    WORK.mkdir(parents=True,exist_ok=True)
    for n in set(source+causal+phys+terminal+width):shutil.copy2(P/n,WORK/n)
    family='closed-loop-worlds'
    def experiment(ident,summary,files,scope,method):
        return dict(id=ident,kind='experiment',text=summary,refs=['closed-loop-worlds-source'],files=files,details=dict(state='executed',family=family,method=method,scope=scope,reproduce='REPRODUCE.md и поставляемый манифест.'))
    records=[dict(id='closed-loop-worlds-source',kind='source',text='Архив исходных пар, штатных наблюдений, гипотетических карт, команд, физического контроля и автономного ABI W9.',refs=[],files=source,details=dict(locator=exp['destination']+'/delivery.json',sha256=exp['manifest'],source_type='frozen-controller-with-paired-physical-episodes',family=family)),
      experiment('closed-loop-worlds-causal','На удержанных картах H24 дала +8/−3 и AUC 0,643. H1 при том же пороге дала +7/−3 и AUC 0,564.',causal,'164 вмешательства на 108 удержанных исходных геометриях с зарегистрированными вариантами движения.','Фиксация 2 согласованных карт, 2 возможных фаз, одинаковых первых ходов, истинных команд W9 и точной гипотетической достижимости после 1, 8, 16 и 24 ходов.'),
      experiment('closed-loop-worlds-natural',msg,phys,'Подбор и две новые обычные сотни по 25 геометрий H1–H4. Порог зафиксирован до всех проспективных исходов.','Независимый повтор полных физически исполненных последовательностей A→B; отдельно однократная и повторная поправки.'),
      experiment('closed-loop-worlds-terminal','1 711 837 команд в терминальном опыте. AUC реального спасения против потери равна 0,686. Оба обученных порога сохранили ответы W9.',terminal,'Исходы парных вмешательств на удержанных геометриях.','Реальное управление замороженной W9 до финиша, отказа или точного повтора публичного состояния, пары показаний и фазы. Порог подбирался на раздельных учебных геометриях.')]
    if (P/'world-count-assessment.json').exists():
        wide=read('world-count-assessment.json')['held'];h=[wide[str(k)]['horizons'][1] for k in (2,4,8)]
        msg2=f'При увеличении числа миров с двух до четырёх изменились решения на {len(h[1]["decision_changes_at_half_vs_two"])} из 164 удержанных вмешательств, с двух до восьми — на {len(h[2]["decision_changes_at_half_vs_two"])}.'
        records.append(experiment('closed-loop-worlds-count',msg2,width,'160 зарегистрированных обучающих и все 164 удержанных вмешательства.','Вложенные префиксы исходного генератора, одинаковые действия и фазы, H24 с замороженным порогом 0,5.'))
    submission=dict(summary=msg,records=records,next=['Использовать заранее зафиксированный порог допуска для решения о независимой центральной проверке.'])
    (WORK/'submission.json').write_text(json.dumps(submission,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(msg,WORK/'submission.json')
if __name__=='__main__':main()
