"""Provisional second-stage model decision fixed before fitting it or inspecting calibration outcomes."""
import argparse,json
from banks import HERE,save,digest
RULE={'primary':'original','upgrade':'hard','last_viable_pair_sum_additional':2,'last_viable_each_minimum_change':0,'fresh_critical_each_allowed_loss':3,'fresh_all_each_allowed_loss':8,'inputs':'direction counts only; no physical outcomes for deciding the architecture','secondary':'If the extra stage misses these conditions, preserve its scores and weights as an unsuccessful development attempt.'}
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','choose']);a=p.parse_args()
    if a.stage=='register':
        assert not(HERE/'hard-fit.json').exists();save(HERE/'variant-rule.json',RULE);return
    assert json.loads((HERE/'variant-rule.json').read_bytes())==RULE;o=json.loads((HERE/'direction-results.json').read_bytes())['sets'];h=json.loads((HERE/'hard-direction-results.json').read_bytes())['sets'];change={k:[h[k]['top'][i]-o[k]['top'][i] for i in (1,2)] for k in ('w9-validation/last-viable','fresh-pick/critical','fresh-pick/all')};z=change['w9-validation/last-viable'];good=(sum(z)>=2 and min(z)>=0 and min(change['fresh-pick/critical'])>=-3 and min(change['fresh-pick/all'])>=-8)
    save(HERE/'development-choice.json',dict(variant='hard' if good else 'original',change=change,criteria=digest(HERE/'variant-rule.json'),results=[digest(HERE/n) for n in ('direction-results.json','hard-direction-results.json')]));print('development choice',good,change,flush=True)
if __name__=='__main__':main()
