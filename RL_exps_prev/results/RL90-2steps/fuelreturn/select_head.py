"""Register train-only alternatives and freeze all action code before independent runs."""
import argparse,datetime,json
from pathlib import Path
from runtime import HERE,ROOT,save
from analysis_support import read,checksum

def best(name,n):
    data=read(name+'-summary.json')
    order=sorted(data['metrics'],key=lambda k:(-data['metrics'][k]['success'],data['metrics'][k]['steps'],int(k)))
    return [data['candidates'][int(k)] for k in order[:n]]
def propose():
    service=read('direct-fit-summary.json')['candidates'][9]
    guard=read('proof-fit-summary.json')['candidates'][0]
    witness=best('surveys-fit',1)[0]
    early={'early_only':read('learned-fit-summary.json')['candidates'][6]}
    combined=best('combination-fit',3);models=best('learned-fit',2);ensembles=best('ensemble-fit',2)
    picks=combined+[dict(chain=[early,service,witness,guard])]+[dict(chain=[service,z,guard]) for z in models+ensembles]+[
        dict(chain=[early,service,z,guard]) for z in ensembles]
    save(HERE/'pick-configs.json',dict(candidates=picks,selection='highest pick100 terminal successes then smallest sum of actions, then earliest index',
         sources={n:checksum(HERE/(n+'-fit-summary.json')) for n in ('direct','proof','surveys','combination','learned','ensemble')}))
def freeze():
    if (HERE/'freeze.json').exists():raise FileExistsError('A preregistered freeze already exists')
    chosen=read('selection-pick-weights.json');save(HERE/'weights.json',chosen)
    config=chosen['weights']
    save(HERE/'reported-configs.json',dict(candidates=[None,{'early_only':config},{'late_only':config},config],labels=['control','before current late stage','after identical late handover','full']))
    own=['fuel_policy.py','runtime.py','survival.py','gate_model.py','fuelreturn.dll','survival.dll','witness.dll','gate.dll','gate.pt','weights.json','reported-configs.json']
    sibling=['departure/release_phase.py','departure/departure_v2.py','departure/train-phase-weights.json','departure/lattice.dll','departure/phase.dll','departure/survey-v2.dll',
        'survey/search.py','survey/policy.py','survey/path_model.py','survey/path-head.pt','survey/paths.bin','survey/paths.dll','survey/spatial_model.py','survey/spatial.pt','survey/spatial.dll','survey/survey.dll']
    proof={str(p.relative_to(HERE)):checksum(p) for p in [HERE/n for n in own]}
    refs={n:checksum(HERE.parent/n) for n in sibling}
    project_refs={n:checksum(ROOT/n) for n in ('results/E-0016/prev-two/cautious_policy.py','results/verification-rl80/wave3-conservative/model.pt',
        'maze/interface.py','maze/environment.py','maze/levels.py','maze/grid.py','maze/memory.py')}
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selection=chosen['selected'],weights=config,
        train=[checksum(HERE/n) for n in ['pick-configs.json','selection-pick-summary.json','selection-pick.jsonl']],
        policy_files=proof,dependency_files=refs,diplom_dependencies=project_refs,closed=['I','II','III','old confirmation'],reports='A and B then dev, no selection or changes after registration')
    save(HERE/'freeze.json',record)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['propose','freeze']);a=p.parse_args()
    (propose if a.action=='propose' else freeze)()
