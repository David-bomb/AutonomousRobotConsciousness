"""Take the common physical configuration before both prospective starts, then seal all inputs."""
import argparse,json,os
from datetime import datetime,timezone
from banks_delay import HERE,SUITE,FAM,MAND,lines,digest,save
from analyze_rides import results,summary
CANON=SUITE/'time-reserve/delay-values'
def register(configs):
    if (HERE/'pick-register.json').exists():raise RuntimeError('Pick already registered')
    assert not list((HERE/'runs-student-pick').glob('*.json')) and not (HERE/'freeze.json').exists()
    pairs=[];entries={}
    for i,item in enumerate(configs):
        prefix,config=item.split(':');pair={}
        for arm in ('zero','dense'):
            key=f'c{i}-{arm}';entries[key]=[prefix+'-'+arm,config];pair[arm]=key
        pairs.append(dict(prefix=prefix,config=config,arms=pair))
    names={'entry_delay.py','infer_delay.py','pair_policy.py','pair_model.py','value_model.py','public_input.py','reserve.dll','large-zero.pt','large-dense.pt','small-zero.pt','small-dense.pt'}
    names.update(model+'.pt' for model,key in entries.values() if model.startswith('pair'))
    save(HERE/'pick-register.json',dict(pairs=pairs,entries=entries,runtime={n:digest(HERE/n) for n in sorted(names)},rule='Choose the common configuration with the most total finishes over both heads, then the higher minimum finish count, then fewer losses of a W9 finish, fewer map-level interventions, and the earlier registered candidate. Both heads share architecture, training and operating point.',registration=digest(HERE/'registration.json'),seed=891137103))
def freeze():
    guard=HERE/'freeze.json'
    if guard.exists():raise RuntimeError('Already frozen')
    assert not list((HERE/'runs-student-first').glob('*.json')) and not list((HERE/'runs-student-second').glob('*.json'))
    reg=json.loads((HERE/'pick-register.json').read_bytes());assert all(digest(HERE/name)==sha for name,sha in reg['runtime'].items());rows=results(HERE/'runs-student-pick');assert len(rows)==100;z=summary(rows);save(HERE/'student-pick-results.json',z);ranks=[]
    for i,pair in enumerate(reg['pairs']):
        parts=[z[pair['arms'][n]] for n in ('zero','dense')];f=[a['finish'] for a in parts];ranks.append((sum(f),min(f),-sum(len(a['losses']) for a in parts),-sum(a['changed_maps'] for a in parts),-i))
    i=max(range(len(ranks)),key=ranks.__getitem__);chosen=reg['pairs'][i];prefix=chosen['prefix'];entries={n:[prefix+'-'+n,chosen['config']] for n in ('zero','dense')}
    names=['entry_delay.py','infer_delay.py','pair_policy.py','pair_model.py','value_model.py','public_input.py','reserve.dll','large-zero.pt','large-dense.pt','small-zero.pt','small-dense.pt']
    if prefix.startswith('pair'):names.extend(prefix+'-'+n+'.pt' for n in ('zero','dense'))
    save(guard,dict(entries=entries,chosen=chosen,frozen_utc=datetime.now(timezone.utc).isoformat(),held_results_present_at_freeze=0,pick_rule=reg['rule'],pick_ranks=ranks,pick_result=digest(HERE/'student-pick-results.json'),pick_registration=digest(HERE/'pick-register.json'),prospective=digest(HERE/'registration.json'),runtime={n:digest(HERE/n) for n in names},family_seal=digest(FAM/'seal.json'),station_proof=digest(MAND/'first_refuel.py'),external_seeds=[891137101,891137102]))
    frozen=digest(guard)
    for arm in entries:
        selection='selection.json' if arm=='dense' else 'zero-selection.json';save(HERE/selection,dict(arm=arm,freeze=frozen))
        manifests=json.loads((FAM/'seal.json').read_bytes())['files'];files={os.path.relpath((FAM/rel).resolve(),CANON).replace('\\','/'):sha for rel,sha in manifests.items()}
        for dep in (FAM/'seal.json',MAND/'first_refuel.py'):files[os.path.relpath(dep,CANON).replace('\\','/')]=digest(dep)
        files.update({name:digest(HERE/name) for name in [*names,'freeze.json',selection]});seal='seal.json' if arm=='dense' else 'zero-seal.json';save(HERE/seal,dict(entry='entry_delay',weights=selection,pythonpath=['.'],files=dict(sorted(files.items()))))
    print('frozen',frozen,chosen,[z[chosen['arms'][n]]['finish'] for n in ('zero','dense')],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=('pick','freeze'));parser.add_argument('configs',nargs='*');a=parser.parse_args();register(a.configs) if a.operation=='pick' else freeze()
