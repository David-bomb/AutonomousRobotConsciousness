"""Зафиксировать непересекающиеся учебные банки до отладки полного множества действий."""
import random,json,hashlib,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))

def main():
    excluded=set()
    for n in ('samples1','samples2','causal1','select1','terminal1'):
        excluded.update(g for _,g in json.loads((HERE/n/'bank.json').read_bytes())['maps'])
    bank=[json.loads(s) for file in ('E-0016/data/train.jsonl','E-0016/sequence/train.jsonl') for s in (ROOT/'results'/file).read_bytes().splitlines()]; assert len({r['geometry'] for r in bank})==len(bank)
    for n,seed,size in [('all_select_bank',2906312,128),('all_terminal_bank',2906313,80)]:
        rng=random.Random(seed);chosen=[]
        for k in range(1,5):
            eligible=[r for r in bank if r['tier']==f'H{k}' and r['geometry'] not in excluded];chosen.extend(rng.sample(eligible,size//4))
        rng.shuffle(chosen);excluded.update(r['geometry'] for r in chosen);folder=HERE/n;folder.mkdir(exist_ok=True);data=dict(seed=seed,maps=[(r['name'],r['geometry']) for r in chosen]);p=folder/'bank.json'
        if p.exists():assert json.loads(p.read_bytes())==json.loads(json.dumps(data))
        else:p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    plan=dict(training='Все легальные действия в зафиксированных 1605 расхождениях на 800 картах causal1, включая ранее проверенные альтернативы.',selection='128 новых учебных геометрий. Отбор по передаче или прямому финишу, далее по числу обоих физических сервисов, далее меньший ID.',ids=[0,4,5,6,8,9,12,27,28,29,30,31,32,33,34],confirmation='Победитель раннего отбора и исходная модель до терминального физического исхода на следующих 80 новых учебных картах. Один выбранный модуль на общем dev с исходным late.',banks={n:hashlib.sha256((HERE/n/'bank.json').read_bytes()).hexdigest() for n in ('all_select_bank','all_terminal_bank')});p=HERE/'all_plan.json'
    if p.exists():assert json.loads(p.read_bytes())==plan
    else:p.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf8')
    print(plan['banks'])
if __name__=='__main__':main()
