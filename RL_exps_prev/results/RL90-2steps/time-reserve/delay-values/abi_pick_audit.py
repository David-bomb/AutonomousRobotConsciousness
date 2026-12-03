"""Check scored ordinary full routes against the shared-prefix implementation used for selection."""
import json
from banks_delay import HERE,lines,save
from entry_delay import load
from abi_rides import trip
def main():
    frozen=json.loads((HERE/'freeze.json').read_bytes());summ=json.loads((HERE/'student-pick-results.json').read_bytes());maps=lines(HERE/'pick-maps.jsonl');allrows=[]
    for arm,selection in [('zero','zero-selection.json'),('dense','selection.json')]:
        key=frozen['chosen']['arms'][arm];res=summ[key];ids=sorted(set([0,25,50,75,*res['gains'][:3],*res['losses'][:3]]));pol=load((HERE/selection).read_bytes())
        for i in ids:
            expected=json.loads((HERE/'runs-student-pick'/f'{i:03}.json').read_bytes())['trips'][key];actual=trip(maps[i],pol);assert actual==expected,(arm,i)
            allrows.append(dict(arm=arm,index=i,geometry=maps[i]['geometry'],actions=actual['length'],outcome=actual['outcome']))
    save(HERE/'pick-abi-audit.json',dict(routes=allrows,all_terminal_stocks_actions_and_interventions_equal=True))
if __name__=='__main__':main()
