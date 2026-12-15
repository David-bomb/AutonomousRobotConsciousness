"""Check diagnostic actions at real public frames while following the recorded authentic W9 path."""
import argparse,hashlib,importlib.util
from base import *
sys.path.insert(0,str(DIP))
from maze.environment import Environment,Status
from maze.interface import Move
from maze.levels import Level
MOVES=tuple(Move)
def main(external):
    folder=DEST if external else P;spec=importlib.util.spec_from_file_location('_public_exit_check',folder/'entry.py');entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    assert entry.frontier.P.resolve()==folder.resolve()
    assert sha(folder/'frontier.dll')==sha(P/'frontier.dll')
    data=read(folder/'counterexamples.json')['affected'];raw=(folder/'train-1600.jsonl').read_bytes().splitlines();indices=[r['index'] for r in data]
    # Each actually changed map plus a deterministic spread of existing ordinary successes.
    successes=[read(f) for f in sorted((folder/'natural').glob('*.json')) if read(f)['group']=='success']
    successes.sort(key=lambda z:hashlib.sha256(('exit-entry-'+z['geometry']).encode()).digest());indices += [z['index'] for z in successes[:5]]
    results=[]
    for index in indices:
        z=read(folder/'natural'/f'{index:04}.json');row=json.loads(raw[index])
        relevant={r['t']:r for r in z['records'] if r['data'].get('reference_action_diff')};relevant.update({r['t']:r for r in z['records'][::max(1,len(z['records'])//5)]})
        for ex in data:
            if ex['index']==index:
                by={r['t']:r for r in z['records']}
                relevant.update({fr['t']:by[fr['t']] for fr in ex['examples']})
        trip=bytes.fromhex(z['actions']);env=Environment(Level.parse('\n'.join([row['name'],f"{row['fuel']} {row['health']}",*row['grid']])))
        arms={m:entry.load((folder/n).read_bytes()) for m,n in [('bounded','selection.json'),('topology','topology.json'),('wave9','wave9.json')]}
        previous=(None,None);cases=[]
        for t,a in enumerate(trip):
            v=env.view
            assert all(policy.previous==previous for policy in arms.values())
            actual={m:int(policy.scores(v).argmax()) for m,policy in arms.items()}
            assert actual['wave9']==a and all(policy.previous==(v.fuel_distance,v.repair_distance) for policy in arms.values())
            if t in relevant:
                targets=relevant[t]['data'];expected={}
                for m in ('bounded','topology'):
                    selected=targets.get('bounded' if m=='bounded' else 'reference');expected[m]=selected[7] if selected else a
                for m in arms:assert actual[m]==expected.get(m,a),(index,t,m,actual,expected,a)
                cases.append(dict(step=t,W9=a,bounded=expected['bounded'],topology=expected['topology']))
            previous=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
        assert env.status.name==z['status']
        results.append(dict(index=index,physical_commands=env.steps,observations=cases))
    dest=P/('published-smoke.json' if external else 'ordinary-entry-check.json')
    write(dest,dict(passed=True,observations=sum(len(z['observations']) for z in results),trips=results,entry_sha=sha(folder/'entry.py'),dll_sha=sha(folder/'frontier.dll'),manifest=sha(folder/'delivery.json') if external else None))
    print(dest.name,len(results),sum(len(z['observations']) for z in results),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--external',action='store_true');main(a.parse_args().external)
