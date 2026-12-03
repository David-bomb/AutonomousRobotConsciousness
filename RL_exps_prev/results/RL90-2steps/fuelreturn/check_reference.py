"""Check that the fixed path-head reproduces the designated survey configuration."""
import numpy as np
from runtime import HERE,MOVES,Status,bank,env_for,early_score,late,save
from search import early,candidates
from analysis_support import ledger
def main():
    rows={r['geometry']:r for r in bank('fit')};count=0
    for z in ledger('control-fit.jsonl')[:32]:
        e=env_for(rows[z['geometry']]);prev=(None,None)
        for c in z['results'][0]['actions']:
            v=e.view
            if late().decide(v) is not None:break
            direct=early(v,prev,candidates()[13]);frozen=early_score(v,prev)
            assert np.array_equal(direct,frozen) and int(frozen.argmax())==int(c),(z['name'],e.steps)
            count+=1;prev=v.fuel_distance,v.repair_distance;e.step(MOVES[int(c)])
    save(HERE/'reference-check.json',dict(maps=32,compared_score_vectors=count,exact_floats=True,source='survey.search.early index 13'))
if __name__=='__main__':main()
