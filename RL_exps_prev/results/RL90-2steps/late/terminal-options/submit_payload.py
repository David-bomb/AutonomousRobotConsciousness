"""Build the terminal-import record linked to terminal-options attempt 1."""
from hashlib import sha256
import json,shutil
from banks import HERE

def main():
    res=json.loads((HERE/'results.json').read_bytes());n=res['candidate'];delivery=json.loads((HERE/'delivery.json').read_bytes());root=HERE.parent/'work/terminal-import/attempt-1';root.mkdir(parents=True,exist_ok=True)
    a=res['held']['first'][n];b=res['held']['second'][n];src='late-terminal-ledger'
    message=f"Импорт terminal-options attempt-1. Кандидат {n} дал {a['success']}/100 (+{a['rescued']}/−{a['lost']}) и {b['success']}/100 (+{b['rescued']}/−{b['lost']}). {res['decision']}"
    source=dict(id=src,kind='source',text='Физический архив terminal-options attempt-1 и замороженная штатная точка входа.',refs=[],files=['delivery.json','export-check.json','seal.json','terminal_entry.py','selection.json','smoke-summary.json','refit-audit.json','README.md','results.json'],
       details=dict(locator=delivery['destination']+'/delivery.json',sha256=sha256((HERE/'delivery.json').read_bytes()).hexdigest(),source_type='local-training-physical-ledger',family='late-wave9-terminal'))
    def fact(i,text,method,scope,files):return dict(id=i,kind='experiment',text=text,refs=[src],files=files,details=dict(state='executed',method=method,scope=scope,reproduce='Исходные действия, карты, контрольные суммы и команды сохранены в README.md и delivery.json.',family='late-wave9-terminal'))
    rr=[source,fact('late-option-training','Устойчивый выбор по фактической награде изменяет исходы на специально отобранных состояниях. Гибридная модель получила шесть дополнительных финишей без потерь, единичная замена дала два. Широкая модель дала +11/−2 на префиксах и +3/−10 при полном старте на 200 калибровочных картах.',
        'Физическое восстановление общего состояния, замкнутое управление до конца, сопоставление с обычным продолжением и единичной заменой.',
        '20 исходных и дополнительные естественные поздние отказы, а также контролируемые жизнеспособные отклонения на 180 исходно успешных геометриях. Префиксы одной геометрии могут повторяться.',
        ['original-base.summary.json','fit-base.summary.json','original-aug.summary.json','causal.summary.json','reward-fit.summary.json','cal-full.summary.json','hybrid-fit.json','terminal-value-fit.json','train-ceiling.json']),
       fact('late-option-horizon','На новой группе из 17 последних спасаемых поздних состояний учитель получил 1, 2, 9, 8 и 17 финишей за одно действие, восемь, двадцать четыре, до следующей станции и до конца соответственно.',
        'Физический ход полнокартного учителя с последующей передачей обычной политике wave9 и сохранением полного следа.',
        'Только обучающая диагностика, 17 поздних отказов и 17 сопоставимых успешных контролей, без передачи привилегированной информации штатному контроллеру.',
        ['teacher-options.summary.json','teacher_options.py','registration.json','bank-audit.json']),
       fact('late-option-release',message,'Обычные полные старты на двух заранее изолированных сотнях, единичная замена, независимое воспроизведение физических маршрутов и проверка стандартного контроллера по всем действиям.',
        'Две новые учебные сотни после единственной заморозки. Комплектные соседние исторические и центральные серии здесь не измерялись.',
        ['freeze.json','held-first.summary.json','held-second.summary.json','held-first.audit.json','held-second.audit.json','paired-witnesses.json','cal-comparison.json','final-causal.summary.json','one-versus-sustained.json'])]
    for rec in rr:
        for file in rec['files']:shutil.copy2(HERE/file,root/file)
    (root/'submission.json').write_text(json.dumps(dict(summary=message,records=rr,next=['Сопоставить со стратегиями общей поздней серии по зафиксированному критерию.']),ensure_ascii=False,indent=2),encoding='utf8');print(root/'submission.json',flush=True)
if __name__=='__main__':main()
